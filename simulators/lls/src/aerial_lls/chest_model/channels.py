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

"""One fixed physical channel drop queried on explicit OFDM coordinates."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import torch

from aerial_lls.channel import (
    derive_channel_matrix,
    derive_tdl_frame,
    flat_frequency_response_for_slot,
    tdl_frame_start_batch,
    tdl_frequency_response_for_slot,
)
from aerial_lls.channel.uma import (
    UmaArray,
    UmaConfig,
    UmaRealization,
    sample_uma,
    uma_frequency_response,
)
from aerial_lls.common.antenna_arrays import canonical_bs_panel
from aerial_lls.phy_abstraction.uma import (
    UMA_BORESIGHTS_DEG,
    UMA_REFERENCE,
    sample_serving_link,
)
from aerial_lls.pusch.config import AwgnChannelConfig, CarrierConfig, TdlChannelConfig
from aerial_lls.pusch.performance_config import performance_case_config
from aerial_lls.srs.config_catalog import SrsCarrierConfig

from .config import CampaignConfig, make_pusch_config, seed_for, wheel_seed_for


def ofdm_symbol_times_seconds(
    carrier: CarrierConfig | SrsCarrierConfig,
    *,
    slot_index: int,
    device="cpu",
    dtype=torch.float64,
) -> torch.Tensor:
    """CP-aware useful-symbol centers; the same coordinates as TDL genie CFR."""
    if type(slot_index) is not int or slot_index < 0:
        raise ValueError("slot_index must be a nonnegative integer")
    centers = []
    symbols = getattr(carrier, "symbols_per_slot", 14)
    start = 0
    local_slot = slot_index % (2**carrier.numerology)
    for symbol in range(symbols):
        index = local_slot * symbols + symbol + 1
        cp = (
            carrier.cp_long
            if index in (1, 1 + 7 * 2**carrier.numerology)
            else carrier.cp_short
        )
        centers.append(start + cp + (carrier.fft_size - 1) / 2.0)
        start += cp + carrier.fft_size
    return (
        torch.tensor(centers, device=device, dtype=dtype) / carrier.sample_rate_hz
        + slot_index * 1e-3 / 2**carrier.numerology
    )


def occupied_frequencies_hz(
    carrier: CarrierConfig, *, device="cpu", dtype=torch.float64
) -> torch.Tensor:
    return (
        torch.arange(
            -carrier.subcarriers // 2,
            carrier.subcarriers // 2,
            device=device,
            dtype=dtype,
        )
        * carrier.subcarrier_spacing_hz
    )


@dataclass
class PreparedChannelDrop:
    """Owned physical state and a deterministic [rx,tx,frequency,time] query."""

    metadata: dict[str, Any]
    _evaluate: Callable[[int], torch.Tensor]
    slot_count: int
    realization: UmaRealization | None = None

    def frequency_response(self, slot_index: int) -> torch.Tensor:
        if type(slot_index) is not int or not 0 <= slot_index < self.slot_count:
            raise ValueError("slot query is outside the prepared drop")
        return self._evaluate(slot_index)


def _base_metadata(config, channel, layers, drop):
    return dict(
        channel=channel,
        condition=channel.removeprefix("uma-")
        if channel.startswith("uma-")
        else ("mixed" if channel == "uma" else channel),
        layers=layers,
        drop=drop,
        backend="torch",
        seeds={
            name: seed_for(config, name, channel=channel, drop=drop)
            for name in ("geometry", "channel")
        },
        base_case_id=7911 if layers == 1 else 7915,
        source_precision=str(config.complex_dtype),
        actual_dtype=str(config.complex_dtype),
        device=str(torch.device(config.device)),
    )


class _TdlResponse:
    def __init__(
        self,
        channel: TdlChannelConfig,
        carrier: CarrierConfig,
        config: CampaignConfig,
    ):
        self.channel, self.carrier, self.config = channel, carrier, config
        self.frame_index = -1
        self.matrix: torch.Tensor | None = None

    def __call__(self, slot):
        frame = slot // 20
        if self.frame_index != frame:
            self.matrix = derive_tdl_frame(
                self.channel,
                frame,
                device=self.config.device,
                dtype=self.config.complex_dtype,
            )
            self.frame_index = frame
        if self.matrix is None:
            raise RuntimeError("TDL frame was not prepared")
        return tdl_frequency_response_for_slot(
            self.matrix,
            self.channel,
            self.carrier,
            slot_index=slot,
            matrix_start_batch=tdl_frame_start_batch(self.channel, frame),
        )


def _prepare_ordinary(config, channel, layers, metadata, full_grid=False):
    case_id = (7911 if layers == 1 else 7915) + {
        "awgn": 0,
        "tdl-a": 1,
        "tdl-b": 2,
        "tdl-c": 3,
    }[channel]
    case = performance_case_config(
        case_id,
        frame_count=config.frames,
        resource_blocks=273 if full_grid else config.resource_blocks,
    )
    propagation = case.channel
    seed = metadata["seeds"]["channel"]
    if channel == "awgn":
        if not isinstance(propagation, AwgnChannelConfig):
            raise TypeError("AWGN donor must resolve an AWGN propagation contract")
        awgn = replace(propagation, matrix_rng_seed=seed)
        matrix = derive_channel_matrix(
            awgn, device=config.device, dtype=config.complex_dtype
        )
        evaluate = lambda slot: flat_frequency_response_for_slot(
            matrix, awgn, case.carrier
        )
    else:
        if not isinstance(propagation, TdlChannelConfig):
            raise TypeError("TDL donor must resolve a TDL propagation contract")
        tdl = replace(propagation, phase_rng_seed=seed)
        evaluate = _TdlResponse(tdl, case.carrier, config)
    metadata.update(
        large_scale_gain_policy="not-applicable",
        base_channel_case_id=case_id,
        time_sampling="existing-CFR-at-OFDM-symbol-centers",
    )
    return PreparedChannelDrop(metadata, evaluate, config.actual_slots_per_drop)


def _uma_configuration(config, channel, layers, metadata, full_grid=False):
    geometry = sample_serving_link(
        UMA_REFERENCE, geometry_seed=metadata["seeds"]["geometry"]
    )
    outdoor = geometry.outdoor
    xyz = geometry.ue_xyz_m
    los = None
    if channel in ("uma-los", "uma-nlos"):
        outdoor = True
        xyz = (*xyz[:2], 1.5)
        los = channel == "uma-los"
    elif channel == "uma-o2i":
        outdoor = False
        los = False
        xyz = (*xyz[:2], 1.5)
    carrier = make_pusch_config(
        config, layers=layers, estimator="ms-mmse", slot_index=0, full_grid=full_grid
    ).carrier
    uma = UmaConfig(
        sample_rate_hz=carrier.sample_rate_hz,
        fft_size=carrier.fft_size,
        bs_xyz_m=geometry.bs_xyz_m,
        ue_xyz_m=xyz,
        outdoor=outdoor,
        los=los,
        ue_array=UmaArray(polarization_deg=(0.0,) if layers == 1 else (0.0, 90.0)),
        bs_orientation_deg=(UMA_BORESIGHTS_DEG[geometry.sector], 6.0, 0.0),
        velocity_mps=(config.speed_kmph / 3.6, 0.0, 0.0),
    )
    metadata.update(
        sector=geometry.sector,
        geometry_rng_policy=geometry.rng_policy,
        bs_array=json.loads(json.dumps(asdict(uma.bs_array))),
        ue_array=json.loads(json.dumps(asdict(uma.ue_array))),
        bs_orientation_deg=list(uma.bs_orientation_deg),
        ue_orientation_deg=list(uma.ue_orientation_deg),
        bs_xyz_m=list(uma.bs_xyz_m),
        ue_xyz_m=list(uma.ue_xyz_m),
        velocity_mps=list(uma.velocity_mps),
        carrier_frequency_hz=uma.carrier_frequency_hz,
        sample_rate_hz=uma.sample_rate_hz,
        building_penetration_loss=uma.building_penetration_loss,
        large_scale_gain_policy="remove-common-pathloss-and-shadow-fading-retain-array-and-fading",
    )
    return uma, carrier


def _record_link(metadata, realization):
    metadata.update(
        los=realization.link.losInd,
        outdoor=realization.config.outdoor,
        pathloss_db=realization.link.pathloss,
        shadow_fading_db=realization.link.SF,
        removed_gain_db=-realization.link.pathloss + realization.link.SF,
        delay_spread_ns=realization.link.DS,
        native_channel_revision="ec40adac1b7c11d2f7c1310794900c2cc6a424ae",
    )
    phases = (
        realization.clusters.randomPhases.detach().cpu().contiguous().numpy().tobytes()
    )
    metadata["phase_sha256"] = hashlib.sha256(phases).hexdigest()


def _wheel_identity():
    distribution = importlib.metadata.distribution("gpu3gppchan")
    binaries = {}
    for name in distribution.files or ():
        if str(name).endswith(".so"):
            path = distribution.locate_file(name)
            binaries[str(name)] = hashlib.sha256(
                Path(str(path)).read_bytes()
            ).hexdigest()
    direct_url = distribution.read_text("direct_url.json")
    archive_info = json.loads(direct_url).get("archive_info", {}) if direct_url else {}
    return dict(
        version=distribution.version,
        native_binary_sha256=binaries,
        archive_info=archive_info,
    )


class _WheelResponse:
    """One-frame CFR cache, replaying a seed only after exact state verification."""

    def __init__(
        self,
        config: CampaignConfig,
        uma: UmaConfig,
        carrier: CarrierConfig,
        seed: int,
    ):
        self.config, self.uma, self.carrier, self.seed = config, uma, carrier, seed
        self.frame_index = -1
        self._realization: UmaRealization | None = None
        self.response: torch.Tensor | None = None
        self._load_frame(0)

    @property
    def realization(self) -> UmaRealization:
        if self._realization is None:
            raise RuntimeError("reference realization was not prepared")
        return self._realization

    def _load_frame(self, frame_index: int) -> None:
        from aerial_lls.channel.uma.wheel import _same_realization, sample_uma_reference

        self.response = None
        self.frame_index = -1
        start = frame_index * 20
        stop = min(start + 20, self.config.actual_slots_per_drop)
        times = torch.cat(
            [
                ofdm_symbol_times_seconds(self.carrier, slot_index=slot)
                for slot in range(start, stop)
            ]
        )
        reference = sample_uma_reference(
            self.uma,
            seed=self.seed,
            times_seconds=times,
            device=self.config.device,
            dtype=self.config.real_dtype,
        )
        if self._realization is None:
            self._realization = reference.realization
        elif not _same_realization(self._realization, reference.realization):
            raise RuntimeError("reference seed replay changed the fixed realization")
        first = self.carrier.fft_size // 2 - self.carrier.subcarriers // 2
        scalar = 10 ** (
            (reference.realization.link.pathloss - reference.realization.link.SF) / 20
        )
        self.response = (
            reference.cfr[:, :, first : first + self.carrier.subcarriers, :] * scalar
        ).to(self.config.complex_dtype)
        self.frame_index = frame_index

    def __call__(self, slot: int) -> torch.Tensor:
        frame_index = slot // 20
        if self.frame_index != frame_index:
            self._load_frame(frame_index)
        if self.response is None:
            raise RuntimeError("reference frame was not prepared")
        first = (slot % 20) * self.carrier.symbols_per_slot
        return self.response[..., first : first + self.carrier.symbols_per_slot]


def _prepare_wheel(config, channel, drop, uma, carrier, metadata):
    seed = wheel_seed_for(config, channel=channel, drop=drop)
    response = _WheelResponse(config, uma, carrier, seed)
    metadata.update(
        backend="gpu3gppchan",
        reference_identity=_wheel_identity(),
        source_precision="complex64",
        reference_time_query_policy="bounded-frame-seed-replay-with-exact-realization-verification",
        reference_max_cached_slots=20,
    )
    metadata["seeds"]["wheel_channel_uint32"] = seed
    _record_link(metadata, response.realization)

    return PreparedChannelDrop(
        metadata, response, config.actual_slots_per_drop, response.realization
    )


def prepare_channel_drop(
    config: CampaignConfig,
    *,
    channel: str,
    layers: int,
    drop: int,
    full_grid: bool = False,
) -> PreparedChannelDrop:
    """Prepare one channel independently of payload/noise and estimator order."""
    if (
        channel != config.channel_model
        or layers not in config.layers
        or not 0 <= drop < config.drops
    ):
        raise ValueError("channel, layers or drop is outside the study selection")
    metadata = _base_metadata(config, channel, layers, drop)
    if not channel.startswith("uma"):
        return _prepare_ordinary(config, channel, layers, metadata, full_grid)
    uma, carrier = _uma_configuration(config, channel, layers, metadata, full_grid)
    if config.backend == "gpu3gppchan":
        return _prepare_wheel(config, channel, drop, uma, carrier, metadata)
    realization = sample_uma(
        uma,
        seed=metadata["seeds"]["channel"],
        device=config.device,
        dtype=config.real_dtype,
    )
    frequencies = occupied_frequencies_hz(
        carrier, device=config.device, dtype=config.real_dtype
    )

    def evaluate(slot):
        return uma_frequency_response(
            realization,
            times_seconds=ofdm_symbol_times_seconds(
                carrier, slot_index=slot, device=config.device, dtype=config.real_dtype
            ),
            frequencies_hz=frequencies,
            remove_large_scale_gain=True,
        )

    _record_link(metadata, realization)
    return PreparedChannelDrop(
        metadata, evaluate, config.actual_slots_per_drop, realization
    )


def sounding_time(carrier: SrsCarrierConfig, slot: int, symbol: int = 13) -> float:
    if type(symbol) is not int or not 0 <= symbol < 14:
        raise ValueError("SRS symbol must be within the slot")
    return ofdm_symbol_times_seconds(carrier, slot_index=slot)[symbol].item()


def srs_link_config(
    config: CampaignConfig,
    rx: int,
    *,
    ue_xyz_m: tuple[float, float, float] = (100.0, 0.0, 1.5),
) -> UmaConfig:
    """Resolve the physical SRS model used by propagation and its profile."""
    return UmaConfig(
        los=config.channel_model == "uma-los",
        outdoor=config.channel_model != "uma-o2i",
        ue_xyz_m=ue_xyz_m,
        bs_array=UmaArray(
            m=canonical_bs_panel(rx)[0],
            n=canonical_bs_panel(rx)[1],
            polarization_deg=(45.0, -45.0),
            pattern="directional",
        ),
        ue_array=UmaArray(),
        bs_orientation_deg=(UMA_BORESIGHTS_DEG[0], 6.0, 0.0),
        velocity_mps=(config.speed_kmph / 3.6, 0.0, 0.0),
    )


def prepare_srs_links(
    config: CampaignConfig, rx: int, users: int, drop: int
) -> tuple[list[UmaRealization | None], list[dict[str, Any]]]:
    """Independent one-port links in the explicitly selected UMa condition."""
    from .srs import srs_profile, study_seed

    states = []
    metadata = []
    for ue in range(users):
        seed = study_seed(config, "channel", drop=drop, ue=ue)
        geometry_seed = study_seed(config, "geometry", drop=drop, ue=ue)
        row: dict[str, Any] = dict(
            drop=drop,
            ue=ue,
            rx_antennas=rx,
            seeds=dict(channel=seed, geometry=geometry_seed),
            channel_model=config.channel_model,
            cyclic_shift_count=users,
            profile_id=srs_profile(config, rx, users)[0],
        )
        if config.channel_model == "awgn":
            states.append(None)
            metadata.append(row)
            continue
        geometry = sample_serving_link(UMA_REFERENCE, geometry_seed=geometry_seed)
        angle = math.radians(
            UMA_BORESIGHTS_DEG[0] - UMA_BORESIGHTS_DEG[geometry.sector]
        )
        x, y = geometry.ue_xyz_m[:2]
        xyz = (
            x * math.cos(angle) - y * math.sin(angle),
            x * math.sin(angle) + y * math.cos(angle),
            1.5,
        )
        uma = srs_link_config(config, rx, ue_xyz_m=xyz)
        state = sample_uma(
            uma, seed=seed, device=config.device, dtype=config.real_dtype
        )
        states.append(state)
        row.update(
            config=json.loads(json.dumps(asdict(uma))),
            pathloss_db=state.link.pathloss,
            shadow_fading_db=state.link.SF,
            delay_spread_ns=state.link.DS,
        )
        metadata.append(row)
    return states, metadata


def srs_frequency_response(
    config: CampaignConfig,
    carrier: SrsCarrierConfig,
    state: UmaRealization | None,
    slot: int,
    rx: int,
) -> torch.Tensor:
    """Physical [Rx, one Tx, occupied frequency] CFR at the SRS symbol."""
    if state is None:
        return torch.ones(
            (rx, 1, carrier.subcarriers),
            dtype=config.complex_dtype,
            device=config.device,
        )
    frequencies = (
        torch.arange(carrier.subcarriers, dtype=config.real_dtype, device=config.device)
        - carrier.subcarriers // 2
    ) * carrier.subcarrier_spacing_hz
    return uma_frequency_response(
        state,
        frequencies_hz=frequencies,
        times_seconds=[sounding_time(carrier, slot)],
        remove_large_scale_gain=True,
    )[..., 0]
