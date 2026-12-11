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

"""The single 500 m / 6 degree UMa reference and lazy gpu3gppchan adapter.

Retain the donor's local CPU geometry RNG, reported gain removal and physical
generator parameters. Payload/noise use LLS Threefry independently. Optional
GPU libraries are imported only when generating a physical UMa realization.
"""

import hashlib
import importlib
import importlib.metadata
import math
from dataclasses import dataclass

import torch

UMA_BORESIGHTS_DEG = (30.0, 150.0, 270.0)


@dataclass(frozen=True, slots=True)
class UmaCondition:
    condition_id: str
    isd_m: float
    downtilt_deg: float
    carrier_frequency_hz: float = 3.5e9
    bandwidth_hz: float = 100e6
    subcarrier_spacing_hz: float = 30e3
    fft_size: int = 4096
    n_prb: int = 273
    speed_kmph: float = 3.0

    def __post_init__(self) -> None:
        if (self.condition_id, self.isd_m, self.downtilt_deg) != (
            "uma_isd500_tilt6",
            500.0,
            6.0,
        ):
            raise ValueError("UMa deployment must be the 500 m / 6 degree reference")
        frozen = dict(
            carrier_frequency_hz=3.5e9,
            bandwidth_hz=100e6,
            subcarrier_spacing_hz=30e3,
            fft_size=4096,
            n_prb=273,
            speed_kmph=3.0,
        )
        if any(
            type(getattr(self, name)) is not type(value) or getattr(self, name) != value
            for name, value in frozen.items()
        ):
            raise ValueError("UMa physical parameters must remain frozen")


UMA_REFERENCE = UmaCondition("uma_isd500_tilt6", 500.0, 6.0)


@dataclass(frozen=True, slots=True)
class ServingLinkGeometry:
    sector: int
    bs_xyz_m: tuple[float, float, float]
    ue_xyz_m: tuple[float, float, float]
    outdoor: bool
    normalized_cell_xy: tuple[float, float]
    geometry_seed: int
    rng_policy: str = "torch-cpu-float64-blake2b-uma-serving-link-v2"


def _namespace_generator(seed, namespace):
    coordinate = f"uma-serving-link-v2:{seed}:{namespace}".encode()
    namespace_seed = int.from_bytes(
        hashlib.blake2b(coordinate, digest_size=8).digest(), "little"
    ) & ((1 << 63) - 1)
    return torch.Generator(device="cpu").manual_seed(namespace_seed)


def _uniform(generator) -> float:
    return float(torch.rand((), generator=generator, dtype=torch.float64))


def _normalized_hex(generator):
    sqrt_three = math.sqrt(3.0)
    while True:
        x = 2.0 * _uniform(generator) - 1.0
        y = 2.0 * _uniform(generator) - 1.0
        if abs(x) < sqrt_three / 2.0 and abs(y) < -abs(x) / sqrt_three + 1.0:
            return x, y


def sample_serving_link(condition, *, geometry_seed):
    """Preserve paired proposals and the per-ISD 35-m rejection criterion."""
    if not isinstance(condition, UmaCondition):
        raise ValueError("geometry requires a frozen typed UMa condition")
    if type(geometry_seed) is not int or not 0 <= geometry_seed < 2**63:
        raise ValueError("geometry seed must be a nonnegative signed-64-bit integer")
    sector_rng = _namespace_generator(geometry_seed, "sector")
    placement_rng = _namespace_generator(geometry_seed, "placement")
    profile_rng = _namespace_generator(geometry_seed, "ue-profile")
    sector = int(torch.randint(0, 3, (), generator=sector_rng))
    radius = condition.isd_m / 3.0
    angle = math.radians(UMA_BORESIGHTS_DEG[sector])
    center_x = radius * math.cos(angle)
    center_y = radius * math.sin(angle)
    while True:
        x, y = _normalized_hex(placement_rng)
        ue_x = center_x + radius * x
        ue_y = center_y + radius * y
        if math.hypot(ue_x, ue_y) > 35.0:
            break
    outdoor = _uniform(profile_rng) < 0.2
    height = 1.5
    if not outdoor:
        maximum_floors = int(torch.randint(4, 9, (), generator=profile_rng))
        floor = math.floor(_uniform(profile_rng) * maximum_floors) + 1
        height += 3.0 * (floor - 1)
    return ServingLinkGeometry(
        sector=sector,
        bs_xyz_m=(0.0, 0.0, 25.0),
        ue_xyz_m=(ue_x, ue_y, height),
        outdoor=outdoor,
        normalized_cell_xy=(x, y),
        geometry_seed=geometry_seed,
    )


def remove_reported_large_scale_gain(raw_cfr, gain_db):
    """Remove reported antenna gain/pathloss/shadowing only, never fading power."""
    if (
        not isinstance(raw_cfr, torch.Tensor)
        or not raw_cfr.is_complex()
        or not raw_cfr.numel()
        or not bool(torch.isfinite(raw_cfr).all())
    ):
        raise ValueError("physical CFR must be a nonempty finite complex tensor")
    if type(gain_db) not in (int, float) or not math.isfinite(gain_db):
        raise ValueError("reported large-scale gain must be finite")
    try:
        scale = 10.0 ** (-gain_db / 20.0)
    except OverflowError as error:
        raise ValueError("large-scale gain removal overflows") from error
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("large-scale gain removal is not representable")
    result = raw_cfr * scale
    if not bool(torch.isfinite(result).all()):
        raise ValueError("gain-removed CFR overflows")
    return result


def _validate_inputs(condition, geometry, channel_seed) -> None:
    if type(channel_seed) is not int or not 0 <= channel_seed < 2**32:
        raise ValueError("gpu3gppchan physical channel seed must fit uint32")
    if not isinstance(condition, UmaCondition) or not isinstance(
        geometry, ServingLinkGeometry
    ):
        raise ValueError(
            "UMa geometry requires typed frozen condition and serving link"
        )
    expected = sample_serving_link(condition, geometry_seed=geometry.geometry_seed)
    if geometry != expected:
        raise ValueError("UMa geometry disagrees with its declared condition/seed")


def build_uma_config(module, condition, geometry, *, channel_seed):
    """Build StatisticalChannel keyword arguments with validated parents.

    Physical generator seeds are uint32, not native payload/noise signed-63-bit
    seeds. Never truncate or silently remap them. Geometry is bound to its full
    condition and local namespace seed before any external constructor runs.
    The supplied module is the optional gpu3gppchan configuration API; this boundary
    keeps that import and CUDA initialization out of ordinary package imports.
    The wheel requires two angle entries even for one polarization. Both
    panels retain P=1, one port and an active slant of zero degrees; the second
    zero is unused binding padding, not an additional polarization.
    """
    _validate_inputs(condition, geometry, channel_seed)
    panels = [
        module.AntPanelConfig(
            n_ant=1,
            ant_size=[1, 1, 1, 1, 1],
            ant_spacing=[2.5, 2.5, 0.5, 0.5],
            ant_polar_angles=[0.0, 0.0],
            ant_model=model,
        )
        for model in (1, 0)
    ]
    location = module.Coordinate(*geometry.bs_xyz_m)
    cells = [
        module.CellParam(
            cid=sector,
            site_id=0,
            loc=location,
            ant_panel_idx=0,
            ant_panel_orientation=[
                float(condition.downtilt_deg),
                float(boresight),
                0.0,
            ],
        )
        for sector, boresight in enumerate(UMA_BORESIGHTS_DEG)
    ]
    ue = module.UtParamCfg(
        uid=0,
        loc=module.Coordinate(*geometry.ue_xyz_m),
        outdoor_ind=int(geometry.outdoor),
        ant_panel_idx=1,
        ant_panel_orientation=[90.0, 0.0, 0.0],
        velocity=[condition.speed_kmph / 3.6, 0.0, 0.0],
    )
    sim = module.SimConfig(
        link_sim_ind=0,
        center_freq_hz=condition.carrier_frequency_hz,
        bandwidth_hz=condition.bandwidth_hz,
        sc_spacing_hz=condition.subcarrier_spacing_hz,
        fft_size=condition.fft_size,
        n_prb=condition.n_prb,
        n_prbg=condition.n_prb,
        n_snapshot_per_slot=1,
        run_mode=4,
        internal_memory_mode=1,
        freq_convert_type=1,
        sc_sampling=1,
        proc_sig_freq=0,
        optional_cfr_dim=0,
        cpu_only_mode=0,
    )
    system = module.SystemLevelConfig(
        scenario=module.Scenario.UMa,
        n_site=1,
        n_sector_per_site=3,
        n_ut=1,
        isd=condition.isd_m,
    )
    return {
        "sim_config": sim,
        "system_level_config": system,
        "link_level_config": module.LinkLevelConfig(fast_fading_type=0),
        "external_config": module.ExternalConfig(
            cell_config=cells, ut_config=[ue], ant_panel_config=panels
        ),
        "rand_seed": channel_seed,
    }


def _software_identity(*, package="gpu3gppchan"):
    """Record optional generator versions without requiring packaging receipts."""
    versions = {}
    for name in (package, "cupy-cuda13x"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "unknown"
    return versions


@dataclass(frozen=True, slots=True)
class NativeUmaParent:
    """Exact raw complex64 and gain-removed parents; not an approval receipt."""

    condition: UmaCondition
    geometry: ServingLinkGeometry
    channel_seed: int
    raw_cfr: torch.Tensor
    decoder_cfr: torch.Tensor
    gain_db: float
    los: bool
    metadata: object

    def __post_init__(self) -> None:
        from .tables import freeze

        object.__setattr__(self, "metadata", freeze(self.metadata))

    def report(self):
        from .tables import _json_value

        return _json_value(self.metadata)

    @property
    def digest(self):
        from .awgn import _digest

        return _digest(self.metadata)

    def validate(self) -> None:
        from .awgn import _device, _digest, sampling_source_digest
        from .measurement import _tensor_hash

        if (
            sampling_source_digest() != self.metadata["source_digest"]
            or _digest(
                (
                    self.condition,
                    self.geometry,
                    self.channel_seed,
                    self.gain_db,
                    self.los,
                )
            )
            != self.metadata["physical_parameters_sha256"]
        ):
            raise ValueError("UMa source/physical parameter parent changed")
        for name in ("raw_cfr", "decoder_cfr"):
            tensor = getattr(self, name)
            if (
                not isinstance(tensor, torch.Tensor)
                or tensor.dtype != torch.complex64
                or tuple(tensor.shape) != (4096,)
                or _tensor_hash(tensor) != self.metadata[name + "_sha256"]
            ):
                raise ValueError("UMa CFR bytes/layout differ from sealed parent")
        if self.raw_cfr.device != self.decoder_cfr.device or not torch.equal(
            self.decoder_cfr,
            remove_reported_large_scale_gain(self.raw_cfr, self.gain_db),
        ):
            raise ValueError("UMa retained gain removal differs from physical parent")
        _, uuid = _device(self.raw_cfr.device, allow_gpu5_overflow=False)
        if uuid != self.metadata["device_uuid"]:
            raise ValueError("UMa physical device changed")
        software = self.report()["software_identity"]
        for package in ("gpu3gppchan", "cu3gppchan"):
            if package in software and software != _software_identity(package=package):
                raise ValueError("UMa optional generator stack changed")

    def native_cfr(self, config):
        """Map a centered FFT snapshot to native full-carrier genie axes.

        Explicitly assumes the donor's centered gpu3gppchan FFT convention;
        the real-generator pilot must verify that convention before science.
        Grants retain their native PRB coordinates inside this full carrier.
        Conversion to complex128 preserves, but cannot improve, the original
        complex64 generator precision. One ref_time=0 snapshot is constant
        over slot-zero symbols; no Doppler evolution or rank lift is invented.
        """
        from aerial_lls.pusch.config import PuschCaseConfig

        self.validate()
        if not isinstance(config, PuschCaseConfig):
            raise ValueError("UMa carrier mapping requires a typed native PUSCH config")
        carrier = config.carrier
        if (
            config.allocation.layers != 1
            or carrier.tx_antennas != 1
            or config.channel.input_antennas != 1
            or config.channel.output_antennas != 1
        ):
            raise ValueError("declared UMa snapshot is SISO only")
        if (
            carrier.fft_size != 4096
            or carrier.subcarriers != 3276
            or carrier.numerology != 1
            or carrier.symbols_per_slot != 14
        ):
            raise ValueError(
                "UMa carrier must match the frozen 273-PRB/4096-FFT/30-kHz condition"
            )
        if carrier.slot_index != 0:
            raise ValueError("UMa ref_time=0 snapshot maps only to declared slot zero")
        tones = self.decoder_cfr[410:3686].to(torch.complex128)
        return tones[None, None, :, None].expand(1, 1, 3276, 14).clone()


def _seal_uma_parent(
    condition,
    geometry,
    *,
    channel_seed,
    raw_cfr,
    gain_db,
    los,
    software_identity,
    device_uuid,
):
    from .awgn import _digest, sampling_source_digest
    from .measurement import _tensor_hash

    _validate_inputs(condition, geometry, channel_seed)
    if (
        not isinstance(raw_cfr, torch.Tensor)
        or raw_cfr.dtype != torch.complex64
        or tuple(raw_cfr.shape) != (4096,)
        or not bool(torch.isfinite(raw_cfr).all())
        or not bool(torch.count_nonzero(raw_cfr))
    ):
        raise ValueError("physical UMa CFR must be finite nonzero complex64[4096]")
    # Own the bytes after DLPack handoff; a generator may reuse its buffers.
    raw = raw_cfr.detach().clone()
    decoder = remove_reported_large_scale_gain(raw, gain_db)
    metadata = dict(
        schema_version=1,
        kind="lls.phy-abstraction.native-uma-parent",
        source_digest=sampling_source_digest(),
        physical_parameters_sha256=_digest(
            (condition, geometry, channel_seed, gain_db, los)
        ),
        raw_cfr_sha256=_tensor_hash(raw),
        decoder_cfr_sha256=_tensor_hash(decoder),
        software_identity=software_identity,
        device_uuid=device_uuid,
        generator_precision="complex64",
        decoder_input_precision="complex64",
        active_cells=[0, 1, 2],
        retained_sector=geometry.sector,
        normalization="reported-antenna-gain-minus-pathloss-plus-shadow-fading-only",
        frequency_layout="cu3gppchan-full-fft-unconverted",
        native_grid_validation="not_performed",
        runtime_eligibility="not_granted",
    )
    return NativeUmaParent(
        condition=condition,
        geometry=geometry,
        channel_seed=channel_seed,
        raw_cfr=raw,
        decoder_cfr=decoder,
        gain_db=gain_db,
        los=los,
        metadata=metadata,
    )


def generate_uma_parent(condition, geometry, *, channel_seed, device="cuda:0"):
    """Generate the full topology on one admitted GPU and retain serving CFR.

    No package installation or implicit GPU fallback. This path still requires a
    real pilot to qualify generator ordering, native grid conversion and resume.
    """
    from .awgn import _device

    requested = torch.device(device)
    if requested.type != "cuda" or requested.index not in (None, 0):
        raise ValueError("physical UMa generation requires authorized local cuda:0")
    _validate_inputs(condition, geometry, channel_seed)
    target, uuid = _device(requested, allow_gpu5_overflow=False)
    # Admission precedes optional imports, which may initialize CUDA.
    try:
        software = _software_identity()
        module = importlib.import_module("gpu3gppchan")
        cupy = importlib.import_module("cupy")
    except importlib.metadata.PackageNotFoundError as error:
        raise ImportError(
            "UMa optional stack is absent; prepare it separately from live workers"
        ) from error
    config = build_uma_config(module, condition, geometry, channel_seed=channel_seed)
    import numpy as np

    with cupy.cuda.Device(0):
        channel = module.StatisticalChannel(**config)
        buffers = [
            cupy.zeros((1, 1, 1, 1, 4096), dtype=cupy.complex64) for _ in range(3)
        ]
        channel.run(
            ref_time=0.0,
            continuous_fading=1,
            active_cell=[0, 1, 2],
            active_ut=[[0], [0], [0]],
            cfr_sc=buffers,
        )
        los_stats = np.zeros((3, 1), dtype=np.float32)
        gain_stats = np.zeros((1, 1), dtype=np.float32)
        channel.dump_los_nlos_stats(los_stats)
        channel.dump_pl_sf_ant_gain_stats(
            gain_stats,
            np.asarray([geometry.sector], dtype=np.int32),
            np.asarray([0], dtype=np.int32),
        )
        stream = getattr(channel, "_stream", None)
        synchronize = getattr(stream, "synchronize", None)
        if not callable(synchronize):
            raise ValueError(
                "gpu3gppchan has no synchronizable evidence-handoff stream"
            )
        synchronize()
        raw = torch.utils.dlpack.from_dlpack(buffers[geometry.sector])[0, 0, 0, 0]
        if raw.device != target:
            raise ValueError("gpu3gppchan output disagrees with admitted device")
        parent = _seal_uma_parent(
            condition,
            geometry,
            channel_seed=channel_seed,
            raw_cfr=raw,
            gain_db=float(gain_stats[0, 0]),
            los=bool(los_stats[geometry.sector, 0]),
            software_identity=software,
            device_uuid=uuid,
        )
    parent.validate()
    return parent
