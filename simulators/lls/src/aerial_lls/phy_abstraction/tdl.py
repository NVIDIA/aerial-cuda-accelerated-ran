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

"""Explicit 23-tap TDL-A parameters for native channel calibration.

Do not substitute the 12-tap TDL-A profile. This adapter supplies
the scaled 23-tap profile to the existing native 48-ray/Threefry generator.
The native FIR discretization remains observable through fir_tap_indices;
it is not claimed bit-equivalent to the donor's continuous-delay CFR model.
SISO and independent square-MIMO adapters preserve the native channel model;
they do not activate a higher-rank scheduling envelope.
"""

import math
from dataclasses import dataclass, replace

from aerial_lls.channel.config import TdlChannelConfig

_NORMALIZED_DELAYS = (
    0.0,
    0.3819,
    0.4025,
    0.5868,
    0.4610,
    0.5375,
    0.6708,
    0.5750,
    0.7618,
    1.5375,
    1.8978,
    2.2242,
    2.1718,
    2.4942,
    2.5119,
    3.0582,
    4.0810,
    4.4579,
    4.5695,
    4.7966,
    5.0066,
    5.3043,
    9.6586,
)
_POWERS_DB = (
    -13.4,
    0.0,
    -2.2,
    -4.0,
    -6.0,
    -8.2,
    -9.9,
    -10.5,
    -7.5,
    -15.9,
    -6.6,
    -16.7,
    -12.4,
    -15.2,
    -10.8,
    -11.3,
    -12.7,
    -16.2,
    -18.3,
    -18.9,
    -16.6,
    -19.9,
    -29.7,
)


@dataclass(frozen=True, slots=True)
class TdlAProfile:
    delay_spread_ns: float

    def __post_init__(self) -> None:
        if type(self.delay_spread_ns) not in (
            int,
            float,
        ) or self.delay_spread_ns not in (30.0, 100.0):
            raise ValueError("TDL-A delay spread must be exactly 30 or 100 ns")

    @property
    def profile_id(self):
        return f"tdl-a-ds{int(self.delay_spread_ns)}ns-v3kmph-23tap-native-fir-v1"

    def native_config(
        self,
        *,
        sample_rate_hz: float,
        channel_seed: int,
        trial_seed: int,
        snr_db: float,
    ) -> TdlChannelConfig:
        """Separate fixed fading phase identity from payload/noise trial seed.

        The caller must bind sample rate to its native 30-kHz carrier, record
        the full typed config, and measure eager/graph parity before scaling.
        Channel power normalization is performed by the native generator,
        not by renormalizing each realized channel to convenient unit power.
        """
        if (
            type(sample_rate_hz) not in (int, float)
            or not math.isfinite(sample_rate_hz)
            or sample_rate_hz <= 0
        ):
            raise ValueError("native TDL sample rate must be finite and positive")
        if type(snr_db) not in (int, float) or not math.isfinite(snr_db):
            raise ValueError("native TDL SNR must be finite")
        for seed in (channel_seed, trial_seed):
            if type(seed) is not int or not 0 <= seed < 2**63:
                raise ValueError(
                    "native TDL seeds must be nonnegative signed-64-bit integers"
                )
        rate = float(sample_rate_hz)
        return TdlChannelConfig(
            profile="TDL-A-native-calibration-23tap",
            snr_db=float(snr_db),
            gain=1.0,
            cfo_hz=0.0,
            delay_seconds=0.0,
            input_antennas=1,
            output_antennas=1,
            rng_seed=trial_seed,
            phase_rng_seed=channel_seed,
            ul_phase_rng_offset=0,
            dl_phase_rng_offset=23 * 48 * 2,
            payload_rng_offset=0,
            doppler_hz=3.5e9 * (3.0 / 3.6) / 299_792_458.0,
            sample_rate_hz=rate,
            sample_period_seconds=1.0 / rate,
            frame_count=1,
            paths_per_tap=48,
            batch_rate_hz=15_000.0,
            path_delays_ns=tuple(self.delay_spread_ns * d for d in _NORMALIZED_DELAYS),
            path_powers_db=_POWERS_DB,
            rx_power_scaling_db=0.0,
            fp16_algorithm=0,
            legacy_slot_channel=False,
        )


def _require_native_carrier(config, antenna_mode):
    from aerial_lls.pusch.config import PuschCaseConfig

    if not isinstance(config, PuschCaseConfig):
        raise ValueError("native TDL generation requires a typed PUSCH carrier")
    if antenna_mode not in ("siso", "independent-square-mimo"):
        raise ValueError("native TDL antenna profile must be explicit")
    rank = config.allocation.layers
    if (
        type(rank) is not int
        or not 1 <= rank <= 4
        or config.carrier.tx_antennas != rank
        or config.channel.input_antennas != rank
        or config.channel.output_antennas != rank
    ):
        raise ValueError(
            "declared native TDL antenna profile requires rank 1..4 square channels"
        )
    if antenna_mode == "siso" and rank != 1:
        raise ValueError("declared TDL-A generation profile is SISO only")
    if config.carrier.numerology != 1:
        raise ValueError("declared native TDL-A calibration requires 30 kHz SCS")
    if (
        type(config.carrier.slot_index) is not int
        or not 0 <= config.carrier.slot_index < 20
    ):
        raise ValueError(
            "native TDL-A slot must be within its declared one-frame realization"
        )
    return rank


@dataclass(frozen=True, slots=True)
class NativeTdlAParent:
    """Sealed native fading inputs; mutable tensor content is rechecked.

    Generation and genie response use LLS's existing device-independent
    primitives. Full fading waveform calibration uses the GPU trial engine;
    this adapter does not introduce an alternative channel approximation.
    """

    channel_config: TdlChannelConfig
    matrix: object
    metadata: object

    def __post_init__(self) -> None:
        from .tables import freeze

        object.__setattr__(self, "metadata", freeze(self.metadata))

    @property
    def digest(self):
        from .awgn import _digest

        return _digest(self.metadata)

    def report(self):
        from .tables import _json_value

        return _json_value(self.metadata)

    def validate(self, config) -> None:
        import torch

        from .awgn import (
            _device,
            _digest,
            awgn_numerical_source_digest,
            sampling_source_digest,
        )
        from .measurement import _tensor_hash

        rank = _require_native_carrier(config, self.metadata["antenna_mode"])
        if (
            self.channel_config.input_antennas != rank
            or self.channel_config.output_antennas != rank
        ):
            raise ValueError(
                "native TDL fading antenna layout differs from declared carrier"
            )
        if (
            sampling_source_digest() != self.metadata["source_digest"]
            or awgn_numerical_source_digest()
            != self.metadata["awgn_numerical_source_digest"]
            or _digest(config.carrier) != self.metadata["carrier_sha256"]
            or _digest(self.channel_config) != self.metadata["channel_config_sha256"]
        ):
            raise ValueError(
                "native fading source/carrier/configuration parent is stale"
            )
        if (
            not isinstance(self.matrix, torch.Tensor)
            or self.matrix.dtype != torch.complex128
            or tuple(self.matrix.shape) != tuple(self.metadata["matrix_shape"])
            or _tensor_hash(self.matrix) != self.metadata["matrix_sha256"]
        ):
            raise ValueError(
                "native fading matrix content/layout differs from sealed parent"
            )
        _, uuid = _device(self.matrix.device, allow_gpu5_overflow=False)
        if uuid != self.metadata["device_uuid"]:
            raise ValueError("native fading parent physical device changed")

    def genie_cfr(self, config):
        from aerial_lls.channel.tdl import tdl_frequency_response_for_slot

        self.validate(config)
        return tdl_frequency_response_for_slot(
            self.matrix,
            self.channel_config,
            config.carrier,
            slot_index=config.carrier.slot_index,
        )


def generate_tdl_a_parent(
    config, profile, *, channel_seed, device="cpu", antenna_mode="siso"
):
    """Generate exactly the native 23-tap/48-ray fixed phase realization.

    Bind a full slot plus its interpolation overlap, preserving native FIR
    delay quantization and unnormalized individual fades. Payload/noise RNG
    values in this canonical parent are placeholders; sampling binds their
    separate per-transport seeds and SNR without regenerating fading phases.
    """
    import torch

    from aerial_lls.channel import derive_tdl_matrix
    from aerial_lls.runtime.numerical_policy import RuntimeConfig

    from .awgn import (
        _device,
        _digest,
        awgn_numerical_source_digest,
        sampling_source_digest,
    )
    from .measurement import _tensor_hash
    from .tables import _json_value

    rank = _require_native_carrier(config, antenna_mode)
    if not isinstance(profile, TdlAProfile):
        raise ValueError(
            "native TDL-A generation requires an explicit 30/100 ns profile"
        )
    target, uuid = _device(device, allow_gpu5_overflow=False)
    channel = profile.native_config(
        sample_rate_hz=config.carrier.sample_rate_hz,
        channel_seed=channel_seed,
        trial_seed=0,
        snr_db=0.0,
    )
    if antenna_mode == "independent-square-mimo":
        channel = replace(
            channel,
            input_antennas=rank,
            output_antennas=rank,
            dl_phase_rng_offset=rank * rank * 23 * 48 * 2,
        )
    start = math.floor(
        config.carrier.slot_index
        * 1e-3
        / (2**config.carrier.numerology)
        / (channel.sample_period_seconds * channel.batch_samples)
    )
    count = (
        start + math.ceil(config.carrier.samples_per_slot / channel.batch_samples) + 1
    )
    runtime = RuntimeConfig.create(
        device=target,
        fidelity="exact",
        precision="fp64",
        noise_backend="threefry",
        backend="prepared",
    )
    with runtime.activated(), torch.no_grad():
        matrix = derive_tdl_matrix(
            channel,
            device=target,
            dtype=torch.complex128,
            start_batch=0,
            num_batches=count,
            stable_ray_reduction=True,
        )
    metadata = dict(
        schema_version=1,
        kind="lls.phy-abstraction.native-tdl-a-parent",
        profile_id=(
            profile.profile_id
            if antenna_mode == "siso"
            else f"{profile.profile_id}-independent-mimo-{rank}x{rank}"
        ),
        antenna_mode=antenna_mode,
        condition_id="tdl-a",
        channel_seed=channel_seed,
        source_digest=sampling_source_digest(),
        awgn_numerical_source_digest=awgn_numerical_source_digest(),
        carrier_sha256=_digest(config.carrier),
        channel_config_sha256=_digest(channel),
        channel_config=_json_value(channel),
        matrix_sha256=_tensor_hash(matrix),
        matrix_shape=list(matrix.shape),
        matrix_start_batch=0,
        matrix_num_batches=count,
        phase_uniform_budget=channel.phase_uniform_count,
        phase_rng_offset=channel.ul_phase_rng_offset,
        stable_ray_reduction=True,
        precision="fp64",
        noise_backend="threefry",
        device_uuid=uuid,
        genie_cfr_validation="not_performed",
        runtime_eligibility="not_granted",
    )
    return NativeTdlAParent(channel, matrix, metadata)
