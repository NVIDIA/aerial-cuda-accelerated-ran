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

"""Explicit coordinates for the paired, received-SNR UMa curve campaign."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, replace
from typing import Any, Literal

import torch

from aerial_lls.common.antenna_arrays import BS_PANEL_PORTS, UE_PANEL_PORTS
from aerial_lls.pusch.config import PuschCaseConfig
from aerial_lls.pusch.performance_config import performance_case_config

FAMILIES = ("srs", "dmrs", "csirs")
DMRS_PATTERNS = ((2,), (2, 11), (2, 7, 11))
DMRS_ESTIMATORS = {"ms-mmse": 1, "dft": 4, "rkhs": 2}


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _validate_selection(
    name: str, values: tuple[Any, ...], allowed: tuple[Any, ...]
) -> None:
    if (
        not values
        or len(set(values)) != len(values)
        or any(v not in allowed for v in values)
    ):
        raise ValueError(f"unsupported, empty or duplicate {name}")
    if name in ("bs_rx", "ue_rx", "csirs_bs_tx", "layers", "cyclic_shifts") and any(
        type(v) is not int for v in values
    ):
        raise ValueError(f"{name} must contain integers")


@dataclass(frozen=True)
class CampaignGroup:
    """One compatible antenna/noise family, prepared once per worker."""

    family: str
    rx: int
    parameter: int = 1

    @property
    def name(self) -> str:
        prefix = {"srs": "srs", "dmrs": "ul", "csirs": "csi"}[self.family]
        if self.family == "csirs":
            return f"{prefix}-{self.parameter}-{self.rx}"
        return f"{prefix}-{self.rx}-{self.parameter}"

    def coordinates(self, config: CampaignConfig) -> list[dict[str, Any]]:
        if self.family == "srs":
            return [
                dict(
                    family=self.family,
                    bs_rx=self.rx,
                    ue_tx=1,
                    cyclic_shifts=self.parameter,
                    estimator=e,
                    symbols=(13,),
                )
                for e in config.srs_estimators
            ]
        if self.family == "dmrs":
            return [
                dict(
                    family=self.family,
                    bs_rx=self.rx,
                    ue_tx=self.parameter,
                    layers=self.parameter,
                    symbols=p,
                    estimator=e,
                )
                for p in config.dmrs_patterns
                for e in config.dmrs_estimators
            ]
        return [
            dict(
                family=self.family,
                bs_tx=self.parameter,
                ue_rx=self.rx,
                csirs_ports=1,
                symbols=(2,),
                estimator="ls-despreading",
                precoder="per-PRG-normalized-MRT-from-SRS-MMSE",
                srs_received_snr_db=20,
            )
        ]


@dataclass(frozen=True)
class CampaignConfig:
    """Full 201-curve baseline; subsets retain channel and noise seed identities.

    Physical-port counts include polarization. Each independent drop spans one
    14-symbol slot; CSI-RS follows its SRS sounding in the next slot. Only the
    qualified single-symbol DMRS patterns are accepted. The SRS path currently
    requires its complete 272-PRB sounding allocation.
    """

    families: tuple[str, ...] = FAMILIES
    bs_rx: tuple[int, ...] = BS_PANEL_PORTS
    ue_rx: tuple[int, ...] = UE_PANEL_PORTS
    csirs_bs_tx: tuple[int, ...] = (4, 64)
    layers: tuple[int, ...] = (1, 2)
    cyclic_shifts: tuple[int, ...] = (1, 2, 4)
    srs_estimators: tuple[str, ...] = ("mmse", "dft", "rkhs")
    dmrs_estimators: tuple[str, ...] = tuple(DMRS_ESTIMATORS)
    dmrs_patterns: tuple[tuple[int, ...], ...] = DMRS_PATTERNS
    snr_db: tuple[float, ...] = tuple(float(x) for x in range(-10, 31, 5))
    drops: int = 1000
    seed: int = 1
    speed_kmph: float = 3.0
    resource_blocks: int = 272
    bootstrap_replicates: int = 2000
    estimator_backend: str = "eager"
    channel_model: str = "uma-nlos"
    precision: Literal["fp32", "fp64"] = "fp32"
    slots_per_drop: int = 1
    snr_reference: str = "received"
    device: str = "cpu"
    backend: str = "torch"

    def __post_init__(self) -> None:
        selections = (
            ("families", FAMILIES),
            ("bs_rx", BS_PANEL_PORTS),
            ("ue_rx", UE_PANEL_PORTS),
            ("csirs_bs_tx", (4, 64)),
            ("layers", (1, 2)),
            ("cyclic_shifts", (1, 2, 4)),
            ("srs_estimators", ("mmse", "dft", "rkhs")),
            ("dmrs_estimators", tuple(DMRS_ESTIMATORS)),
            ("dmrs_patterns", DMRS_PATTERNS),
        )
        for name, allowed in selections:
            values = (
                tuple(tuple(p) for p in self.dmrs_patterns)
                if name == "dmrs_patterns"
                else tuple(getattr(self, name))
            )
            _validate_selection(name, values, allowed)
            object.__setattr__(self, name, values)
        self._validate_runtime()
        self._validate_diagnostics()

    def _normalize_device(self):
        try:
            target = torch.device(self.device)
        except (RuntimeError, ValueError, TypeError) as error:
            raise ValueError("invalid campaign device") from error
        if target.type not in ("cpu", "cuda"):
            raise ValueError("only CPU and CUDA study devices are supported")
        object.__setattr__(
            self,
            "device",
            "cpu"
            if target.type == "cpu"
            else f"cuda:{target.index if target.index is not None else 0}",
        )

    def _validate_diagnostics(self):
        self._normalize_device()
        if self.precision not in ("fp32", "fp64"):
            raise ValueError("precision must be fp32 or fp64")
        if self.channel_model not in (
            "awgn",
            "tdl-a",
            "tdl-b",
            "tdl-c",
            "uma",
            "uma-los",
            "uma-nlos",
            "uma-o2i",
        ):
            raise ValueError("unsupported channel model")
        if "csirs" in self.families and self.channel_model not in (
            "uma-nlos",
            "uma-los",
            "uma-o2i",
        ):
            raise ValueError("CSI-RS requires an explicit UMa sounding condition")
        if "srs" in self.families and self.channel_model not in (
            "awgn",
            "uma-nlos",
            "uma-los",
            "uma-o2i",
        ):
            raise ValueError("SRS supports AWGN and explicit UMa conditions")
        if (
            self.channel_model not in ("uma-nlos", "uma-los", "uma-o2i")
            and "dmrs" in self.families
            and self.bs_rx != (4,)
        ):
            raise ValueError(
                "DMRS channel controls require the four-port reference panel"
            )
        if type(self.slots_per_drop) is not int or self.slots_per_drop < 1:
            raise ValueError("slots_per_drop must be positive")
        if self.snr_reference not in ("received", "transmit") or (
            self.snr_reference != "received" and self.families != ("srs",)
        ):
            raise ValueError("transmit SNR is an SRS-only diagnostic")
        if self.backend not in ("torch", "gpu3gppchan") or (
            self.backend != "torch" and self.families != ("dmrs",)
        ):
            raise ValueError("the reference wheel backend is a DMRS-only diagnostic")
        if self.backend == "gpu3gppchan" and self.bs_rx != (4,):
            raise ValueError(
                "the reference wheel requires the qualified four-port BS panel"
            )

    def _validate_runtime(self) -> None:
        for name, minimum in (("drops", 1), ("seed", 0), ("bootstrap_replicates", 2)):
            value = getattr(self, name)
            if type(value) is not int or not minimum <= value < 2**63:
                raise ValueError(f"invalid {name}")
        snrs = tuple(float(v) for v in self.snr_db)
        if (
            not snrs
            or len(set(snrs)) != len(snrs)
            or any(not math.isfinite(v) or not -100 <= v <= 100 for v in snrs)
        ):
            raise ValueError(
                "SNR coordinates must be unique finite values in [-100,100]"
            )
        object.__setattr__(self, "snr_db", snrs)
        if not math.isfinite(self.speed_kmph) or self.speed_kmph < 0:
            raise ValueError("speed must be finite and nonnegative")
        if (
            type(self.resource_blocks) is not int
            or not 4 <= self.resource_blocks <= 272
            or self.resource_blocks % 4
        ):
            raise ValueError("resource_blocks must be a multiple of four in [4,272]")
        if "srs" in self.families and self.resource_blocks != 272:
            raise ValueError("SRS requires the fixed 272-PRB sounding allocation")
        if self.estimator_backend not in ("eager", "graph"):
            raise ValueError("estimator_backend must be eager or graph")

    @property
    def real_dtype(self):
        return torch.float32 if self.precision == "fp32" else torch.float64

    @property
    def complex_dtype(self):
        return torch.complex64 if self.precision == "fp32" else torch.complex128

    @property
    def frames(self) -> int:
        return (self.slots_per_drop + 19) // 20

    @property
    def actual_slots_per_drop(self) -> int:
        return self.slots_per_drop

    def _family_groups(self, family: str) -> list[CampaignGroup]:
        if family == "srs":
            return [
                CampaignGroup(family, rx, cs)
                for rx in self.bs_rx
                for cs in self.cyclic_shifts
            ]
        if family == "dmrs":
            return [
                CampaignGroup(family, rx, layer)
                for rx in self.bs_rx
                for layer in self.layers
            ]
        return [
            CampaignGroup(family, rx, bs)
            for bs in self.csirs_bs_tx
            for rx in self.ue_rx
        ]

    def groups(self) -> tuple[CampaignGroup, ...]:
        return tuple(
            group
            for family in FAMILIES
            if family in self.families
            for group in self._family_groups(family)
        )

    def curve_coordinates(self) -> list[dict[str, Any]]:
        return [c for group in self.groups() for c in group.coordinates(self)]

    def manifest(self) -> dict[str, Any]:
        return dict(
            schema="lls.chest-campaign.v2",
            manifest_revision=1,
            configuration=asdict(self),
            curve_count=len(self.curve_coordinates()),
            drops=self.drops,
            snr_db=self.snr_db,
            channel_model=self.channel_model,
            condition=(
                self.channel_model.removeprefix("uma-")
                if self.channel_model.startswith("uma-")
                else self.channel_model
            ),
            outdoor=False
            if self.channel_model == "uma-o2i"
            else True
            if self.channel_model in ("uma-los", "uma-nlos")
            else None,
            condition_profile=self.channel_model,
            ue_height_m=1.5
            if self.channel_model in ("uma-nlos", "uma-los", "uma-o2i")
            else None,
            building_penetration_loss=0,
            indoor_los_semantics="not represented by the native O2I profile; requires separate qualification",
            speed_kmph=self.speed_kmph,
            carrier_frequency_hz=3.5e9,
            subcarrier_spacing_hz=30e3,
            fft_size=4096,
            sample_rate_hz=122.88e6,
            grid_prbs=273,
            allocated_prbs=self.resource_blocks,
            normal_cp=True,
            symbols_per_slot=14,
            allocation_symbols=list(range(14)),
            symbol_indices="zero-based",
            precision=self.precision,
            channel_backend=self.backend
            if self.backend == "gpu3gppchan" and self.channel_model.startswith("uma")
            else "native-pytorch",
            snr_reference=self.snr_reference,
            slots_per_drop=self.slots_per_drop,
            pilot_power_control="unit desired pilot power averaged over pilot REs and Rx ports per drop/configuration; no per-antenna equalization",
            noise="proper CN(0,1), scaled by 10**(-snr_db/20), without empirical renormalization",
            rng_policy="initial-dmrs-csirs-v1 for DMRS/CSI-RS; native SRS study_seed for SRS; independent drop coordinates; device-specific Torch RNG",
            pairing="channel and noise shared across SNR/estimators/patterns within compatible antenna families",
            dmrs=dict(
                measurement_direction="uplink",
                downlink_use="uplink DMRS curves are the selected proxy; no separate PDSCH receiver or downlink equivalence qualification",
                type=1,
                comb=2,
                max_length=1,
                mapping_type="A",
                patterns=self.dmrs_patterns,
            ),
            srs=dict(
                comb=4,
                symbols=[13],
                prg_prbs=4,
                sequence_id=3,
                hopping=False,
                shifts={1: [0], 2: [0, 6], 4: [0, 3, 6, 9]},
                tx_ports_per_ue=1,
            ),
            truth=dict(
                srs="physical sounding-comb complex mean over 4 PRBs, physical phase restored",
                dmrs="physical per-tone layer CFR at pilot occasions, including transmit layer-power scaling",
                csirs="effective H_DL(t_CSI) W_SRS at actual CSI-RS REs",
            ),
            data_metric="separate diagnostic: complex-linear interpolation versus symbol index with endpoint hold, compared to physical per-tone CFR on actual data REs",
            csirs=dict(
                row=2,
                density=1,
                cdm="none",
                ports=1,
                symbols=[2],
                slot=1,
                beam="unit-norm MRT per 4 PRBs from noisy SRS MMSE; no oracle fallback",
                srs_received_snr_db=20,
                srs_slot=0,
                srs_symbols=[13],
                sounding_ue_port=0,
                srs_sequence_id=3,
                scrambling_id=0,
            ),
            channel_time_sampling="CFR at CP-aware useful OFDM symbol centers",
            exclusions=[
                "additional intercell interferers",
                "waveform ICI/CP overflow",
                "added timing/CFO",
                "production data equalization/decoding",
                "BLER/CQI calibration",
            ],
            qualification="conditional frequency-grid diagnostics; shared-input UMa checks do not close independent-population statistical qualification",
        )


RNG_POLICY = "lls-chest-v1"
ESTIMATORS = DMRS_ESTIMATORS


def _count(value, name, *, minimum=1, maximum=None):
    if (
        type(value) is not int
        or value < minimum
        or (maximum is not None and value > maximum)
    ):
        raise ValueError(f"{name} must be an integer within the supported range")


def make_pusch_config(
    config: CampaignConfig,
    *,
    layers: int,
    estimator: str,
    slot_index: int,
    full_grid: bool = False,
) -> PuschCaseConfig:
    """Resolve a fresh TC7911/7915 allocation without changing catalog objects."""
    if layers not in (1, 2) or estimator not in ESTIMATORS:
        raise ValueError("unsupported layer count or estimator")
    _count(slot_index, "slot_index", minimum=0)
    case = performance_case_config(
        7911 if layers == 1 else 7915,
        frame_count=config.frames,
        resource_blocks=273 if full_grid else config.resource_blocks,
    )
    if case.precoding_enabled or case.transform_precoding:
        raise ValueError("this study requires explicit identity port-to-layer mapping")
    return replace(
        case,
        carrier=replace(
            case.carrier, slot_index=slot_index % 2, frame_slot_index=slot_index % 20
        ),
        receiver=replace(case.receiver, channel_estimator=ESTIMATORS[estimator]),
    )


def _seed_digest(config, namespace, channel, drop, slot, *, bits, policy):
    coordinate = json.dumps(
        [policy, config.seed, namespace, channel, drop, slot], separators=(",", ":")
    ).encode()
    return int.from_bytes(
        hashlib.blake2b(coordinate, digest_size=8 if bits == 63 else 4).digest(),
        "little",
    ) & ((1 << bits) - 1)


def seed_for(
    config: CampaignConfig,
    namespace: str,
    *,
    channel: str,
    drop: int,
    slot: int | None = None,
) -> int:
    """BLAKE2b signed-63-bit namespaces exclude estimator, SNR and loop order."""
    if namespace not in ("geometry", "channel", "payload", "noise"):
        raise ValueError("unknown study RNG namespace")
    _count(drop, "drop", minimum=0)
    if namespace in ("payload", "noise"):
        _count(slot, "slot", minimum=0)
    elif slot is not None:
        raise ValueError("geometry/channel seeds do not contain slot coordinates")
    return _seed_digest(
        config, namespace, channel, drop, slot, bits=63, policy=RNG_POLICY
    )


def wheel_seed_for(config: CampaignConfig, *, channel: str, drop: int) -> int:
    """Independent uint32 digest, not truncation of the native channel seed."""
    return _seed_digest(
        config,
        "channel",
        channel,
        drop,
        None,
        bits=32,
        policy=RNG_POLICY + "-wheel-uint32",
    )
