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

"""Shared slot state staged and published by the session transaction."""

from __future__ import annotations

from dataclasses import dataclass

from aerial_lls.runtime import EntityIds, RngState


@dataclass(frozen=True, slots=True)
class RadioLinkRuntimeState:
    """Committed temporal state for one physical UE-to-RU radio link."""

    link_id: str
    version: int = 0
    absolute_slot: int = 0
    fading_state: object | None = None

    def __post_init__(self) -> None:
        if not self.link_id:
            raise ValueError("radio-link runtime state requires an identity")
        if self.version < 0 or self.absolute_slot < 0:
            raise ValueError("radio-link state versions must be nonnegative")


@dataclass(frozen=True, slots=True)
class RadioUnitRuntimeState:
    """Committed shared receive/noise boundary for one RU."""

    radio_unit_id: str
    version: int = 0
    noise_version: int = 0
    rng_seed: int = 0
    rng_offset: int = 0

    def __post_init__(self) -> None:
        if not self.radio_unit_id:
            raise ValueError("radio-unit runtime state requires an identity")
        if (
            min(
                self.version,
                self.noise_version,
                self.rng_seed,
                self.rng_offset,
            )
            < 0
        ):
            raise ValueError("radio-unit state values must be nonnegative")


@dataclass(frozen=True, slots=True)
class ChannelEstimateState:
    """Versioned estimate owned by PHY-DU and addressable by later channels."""

    estimate_id: str
    ue_id: str
    cell_id: str
    source_channel: str
    source_state_version: int
    value: object

    def __post_init__(self) -> None:
        if not all((self.estimate_id, self.ue_id, self.cell_id, self.source_channel)):
            raise ValueError("channel-estimate identities must not be empty")
        if self.source_state_version < 0:
            raise ValueError("channel-estimate version must be nonnegative")


@dataclass(frozen=True, slots=True)
class BeamWeightState:
    """Versioned UL/DL beam weights derived from accepted SRS estimates."""

    weight_id: str
    placement: str
    coefficient_buffer_index: int
    source_estimate_ids: tuple[str, ...]
    source_state_version: int
    value: object

    def __post_init__(self) -> None:
        if not self.weight_id or self.placement not in ("ul", "dl"):
            raise ValueError("beam-weight identity or placement is invalid")
        if self.coefficient_buffer_index < 0 or self.source_state_version < 0:
            raise ValueError("beam-weight indices and versions must be nonnegative")
        if not self.source_estimate_ids:
            raise ValueError("beam weights require source estimate identities")


@dataclass(frozen=True, slots=True)
class SharedStateUpdate:
    """Channel-proposed additions to common slot state."""

    fading_by_link: tuple[tuple[str, object], ...] = ()
    channel_estimates: tuple[ChannelEstimateState, ...] = ()
    beam_weights: tuple[BeamWeightState, ...] = ()


@dataclass(frozen=True, slots=True)
class SharedSlotState:
    """Immutable state published atomically with clock/channel/results/RNG."""

    version: int = 0
    radio_links: tuple[RadioLinkRuntimeState, ...] = ()
    radio_units: tuple[RadioUnitRuntimeState, ...] = ()
    channel_estimates: tuple[ChannelEstimateState, ...] = ()
    beam_weights: tuple[BeamWeightState, ...] = ()

    def __post_init__(self) -> None:
        if self.version < 0:
            raise ValueError("shared slot-state version must be nonnegative")
        identities = (
            tuple(value.link_id for value in self.radio_links),
            tuple(value.radio_unit_id for value in self.radio_units),
            tuple(value.estimate_id for value in self.channel_estimates),
            tuple(value.weight_id for value in self.beam_weights),
        )
        if any(len(values) != len(set(values)) for values in identities):
            raise ValueError("shared slot state requires unique owner identities")

    def radio_link(self, link_id: str) -> RadioLinkRuntimeState:
        try:
            return next(value for value in self.radio_links if value.link_id == link_id)
        except StopIteration as error:
            raise KeyError(link_id) from error

    def radio_unit(self, radio_unit_id: str) -> RadioUnitRuntimeState:
        try:
            return next(
                value
                for value in self.radio_units
                if value.radio_unit_id == radio_unit_id
            )
        except StopIteration as error:
            raise KeyError(radio_unit_id) from error


def advance_shared_state(
    committed: SharedSlotState,
    *,
    entities: tuple[EntityIds, ...],
    absolute_slot: int,
    rng: RngState,
    update: SharedStateUpdate = SharedStateUpdate(),
) -> SharedSlotState:
    """Build, but do not publish, one slot-wide shared-state candidate."""

    fading = dict(update.fading_by_link)
    if len(fading) != len(update.fading_by_link):
        raise ValueError("shared-state update contains duplicate radio links")
    estimate_ids = tuple(value.estimate_id for value in update.channel_estimates)
    if len(estimate_ids) != len(set(estimate_ids)):
        raise ValueError("shared-state update contains duplicate estimates")
    weight_ids = tuple(value.weight_id for value in update.beam_weights)
    if len(weight_ids) != len(set(weight_ids)):
        raise ValueError("shared-state update contains duplicate beam weights")
    link_states = {value.link_id: value for value in committed.radio_links}
    unit_states = {value.radio_unit_id: value for value in committed.radio_units}
    entity_links = {entity.radio_link_id: entity for entity in entities}
    unknown_fading = set(fading) - set(entity_links)
    if unknown_fading:
        raise ValueError("shared-state update refers to an inactive radio link")
    for entity in entity_links.values():
        prior_link = link_states.get(
            entity.radio_link_id,
            RadioLinkRuntimeState(entity.radio_link_id),
        )
        link_states[entity.radio_link_id] = RadioLinkRuntimeState(
            link_id=entity.radio_link_id,
            version=prior_link.version + 1,
            absolute_slot=absolute_slot,
            fading_state=fading.get(entity.radio_link_id, prior_link.fading_state),
        )
    entity_units = {entity.radio_unit_id: entity for entity in entities}
    for entity in entity_units.values():
        prior_unit = unit_states.get(
            entity.radio_unit_id,
            RadioUnitRuntimeState(entity.radio_unit_id),
        )
        unit_states[entity.radio_unit_id] = RadioUnitRuntimeState(
            radio_unit_id=entity.radio_unit_id,
            version=prior_unit.version + 1,
            noise_version=prior_unit.noise_version + 1,
            rng_seed=rng.seed,
            rng_offset=rng.offset,
        )
    estimates = {value.estimate_id: value for value in committed.channel_estimates}
    for estimate in update.channel_estimates:
        estimates[estimate.estimate_id] = estimate
    weights = {value.weight_id: value for value in committed.beam_weights}
    for weight in update.beam_weights:
        missing = set(weight.source_estimate_ids) - set(estimates)
        if missing:
            raise ValueError("beam weights refer to unavailable SRS estimates")
        weights[weight.weight_id] = weight
    return SharedSlotState(
        version=committed.version + 1,
        radio_links=tuple(link_states[key] for key in sorted(link_states)),
        radio_units=tuple(unit_states[key] for key in sorted(unit_states)),
        channel_estimates=tuple(estimates[key] for key in sorted(estimates)),
        beam_weights=tuple(weights[key] for key in sorted(weights)),
    )


__all__ = [
    "BeamWeightState",
    "ChannelEstimateState",
    "RadioLinkRuntimeState",
    "RadioUnitRuntimeState",
    "SharedSlotState",
    "SharedStateUpdate",
    "advance_shared_state",
]
