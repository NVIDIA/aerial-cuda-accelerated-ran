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

"""Optional real-wheel oracle for native UMa differential validation.

The numerical model and sampler do not import this module. Reference outputs
are owned copies; the native library can reuse its buffers after each query.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, fields
from types import ModuleType
from typing import Any

import torch
from torch.utils import dlpack

from .config import UmaArray, UmaConfig
from .reference import realization_from_reference
from .state import UmaCir, UmaRealization


@dataclass(frozen=True)
class UmaReferenceResult:
    realization: UmaRealization
    cir: UmaCir
    cfr: torch.Tensor
    frequencies_hz: torch.Tensor
    version: str


def _same_realization(first: UmaRealization, second: UmaRealization) -> bool:
    if first.config != second.config or first.link != second.link:
        return False
    for field in fields(first.clusters):
        left, right = (
            getattr(first.clusters, field.name),
            getattr(second.clusters, field.name),
        )
        if left is None or right is None:
            if left is not right:
                return False
        elif not torch.equal(left, right):
            return False
    return True


def _panel(module: ModuleType, array: UmaArray) -> Any:
    return module.AntPanelConfig(
        n_ant=array.num_ports,
        ant_size=[1, 1, array.m, array.n, len(array.polarization_deg)],
        ant_spacing=[
            2.5,
            2.5,
            array.horizontal_spacing_wavelengths,
            array.vertical_spacing_wavelengths,
        ],
        ant_polar_angles=list(array.polarization_deg)
        + [0.0] * (2 - len(array.polarization_deg)),
        ant_model=int(array.pattern == "directional"),
    )


def _reference_model(config: UmaConfig, seed: int) -> tuple[Any, str]:
    import gpu3gppchan as module

    if config.parameter_version != "rel19":
        raise ValueError("the pinned wheel reference uses Rel19 UMa parameters")
    if config.indoor_distance_m is not None:
        raise ValueError("the wheel does not accept a supplied indoor distance")
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2**32:
        raise ValueError("reference channel seed must be a uint32 integer")
    # Velocity-only reference queries hold geometry fixed but set UE azimuth
    # from velocity. Reject incompatible orientations instead of changing them.
    azimuth = math.degrees(math.atan2(config.velocity_mps[1], config.velocity_mps[0]))
    if abs(math.remainder(config.ue_orientation_deg[0] - azimuth, 360.0)) > 1e-6:
        raise ValueError(
            "fixed-geometry wheel queries require UE azimuth aligned with velocity"
        )
    alpha, beta, gamma = config.bs_orientation_deg
    cells = [
        module.CellParam(
            cid=index,
            site_id=0,
            loc=module.Coordinate(*config.bs_xyz_m),
            ant_panel_idx=0,
            ant_panel_orientation=[beta, alpha + 120 * index, gamma],
        )
        for index in range(3)
    ]
    ue_alpha, ue_beta, ue_gamma = config.ue_orientation_deg
    user = module.UtParamCfg(
        uid=0,
        loc=module.Coordinate(*config.ue_xyz_m),
        outdoor_ind=int(config.outdoor),
        ant_panel_idx=1,
        ant_panel_orientation=[ue_beta + 90, ue_alpha, ue_gamma],
        velocity=list(config.velocity_mps),
    )
    scs = config.sample_rate_hz / config.fft_size
    prbs = min(273, config.fft_size // 12)
    if prbs < 1:
        raise ValueError("reference FFT must cover at least one PRB")
    sim = module.SimConfig(
        link_sim_ind=0,
        center_freq_hz=config.carrier_frequency_hz,
        bandwidth_hz=100e6,
        sc_spacing_hz=scs,
        fft_size=config.fft_size,
        n_prb=prbs,
        n_prbg=prbs,
        n_snapshot_per_slot=1,
        run_mode=4,
        internal_memory_mode=1,
        freq_convert_type=1,
        sc_sampling=1,
        proc_sig_freq=0,
        optional_cfr_dim=0,
        cpu_only_mode=0,
    )
    forced = -1.0 if config.los is None else float(config.los)
    system = module.SystemLevelConfig(
        scenario=module.Scenario.UMa,
        n_site=1,
        n_sector_per_site=3,
        n_ut=1,
        isd=500.0,
        force_los_prob=[0.0, forced],
        enable_per_tti_lsp=0,
        optional_pl_ind=int(config.optional_nlos_pathloss),
        o2i_building_penetr_loss_ind=config.building_penetration_loss,
        enable_propagation_delay=int(config.include_propagation_delay),
    )
    model = module.StatisticalChannel(
        sim_config=sim,
        system_level_config=system,
        link_level_config=module.LinkLevelConfig(fast_fading_type=0),
        external_config=module.ExternalConfig(
            cell_config=cells,
            ut_config=[user],
            ant_panel_config=[
                _panel(module, config.bs_array),
                _panel(module, config.ue_array),
            ],
        ),
        rand_seed=seed,
    )
    return model, module.__version__


def sample_uma_reference(
    config: UmaConfig,
    *,
    seed: int,
    times_seconds: torch.Tensor | Sequence[float],
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float64,
) -> UmaReferenceResult:
    """Export owned state, sampled CIR and full-FFT CFR from the GPU wheel.

    Requires the optional gpu3gppchan wheel and CuPy. Reference synthesis uses
    complex64 and runs on the currently selected local CUDA device, regardless
    of the device requested for the returned tensors.

    Args:
        config: Matching fixed geometry and arrays. UE azimuth must align with
            its horizontal velocity for the wheel's fixed-geometry queries.
        seed: Reference model's uint32 seed; independent drops require disjoint
            initializer streams, not merely consecutive seeds.
        times_seconds: Nonempty ordered finite one-dimensional tensor or
            sequence of nonnegative absolute query times in seconds.
        device: Torch device or device string for owned output tensors.
        dtype: Real state/frequency precision, torch.float32 or torch.float64.
            Increasing it does not increase the wheel's synthesis precision.

    Returns:
        UmaReferenceResult containing the exported realization, CIR with
        integer sample delays and complex64 coefficients [rx, tx, tap, time],
        complex64 CFR [rx, tx, frequency, time], signed frequency offsets in Hz
        and the reference package version. Uplink uses BS-RX/UE-TX axes;
        downlink uses UE-RX/BS-TX axes. All returned buffers are owned copies.
    """
    times = torch.as_tensor(times_seconds, dtype=torch.float64, device="cpu")
    if (
        times.ndim != 1
        or times.numel() == 0
        or not bool(torch.isfinite(times).all())
        or bool((times < 0).any())
    ):
        raise ValueError("reference times must be a nonempty finite nonnegative vector")
    if bool((times[1:] < times[:-1]).any()):
        raise ValueError("reference times must be ordered")
    import cupy as cp
    import numpy as np

    model, version = _reference_model(config, seed)
    n_ue, n_bs = config.ue_array.num_ports, config.bs_array.num_ports
    taps = cp.zeros((1, 1, n_ue, n_bs, 24), dtype=cp.complex64)
    delays = cp.zeros((1, 24), dtype=cp.uint16)
    count = cp.zeros((1,), dtype=cp.uint16)
    cfr = cp.zeros((1, 1, n_ue, n_bs, config.fft_size), dtype=cp.complex64)
    all_cir, all_cfr = [], []
    initial = None
    offsets = None
    for time in times.tolist():
        model.run(
            ref_time=time,
            continuous_fading=1,
            active_cell=[0],
            active_ut=[[0]],
            ut_new_velocity=np.asarray([config.velocity_mps], dtype=np.float32),
            cir_coe=[taps],
            cir_norm_delay=[delays],
            cir_n_taps=[count],
            cfr_sc=[cfr],
        )
        model._stream.synchronize()
        realization = realization_from_reference(
            config,
            model.get_link_params_host()[0],
            model.get_cluster_params_host()[0],
            device=device,
            dtype=dtype,
        )
        if initial is None:
            initial = realization
        elif not _same_realization(initial, realization):
            raise RuntimeError("reference time query changed the fixed realization")
        n_taps = int(count[0].item())
        current = (
            dlpack.from_dlpack(delays)[0, :n_taps]
            .to(device=device, dtype=torch.int64)
            .clone()
        )
        if offsets is None:
            offsets = current
        elif not torch.equal(offsets, current):
            raise RuntimeError("reference time query changed CIR tap offsets")
        for output, destination, length in (
            (taps, all_cir, n_taps),
            (cfr, all_cfr, config.fft_size),
        ):
            value = dlpack.from_dlpack(output)[0, 0, ..., :length]
            if config.uplink:
                value = value.transpose(0, 1)
            destination.append(value.to(device=device).clone())
        if torch.device(device).type == "cuda":
            # The next wheel run writes these buffers on an independent stream.
            # Complete owned delay/CIR/CFR copies before allowing buffer reuse.
            torch.cuda.current_stream(device).synchronize()
    assert initial is not None and offsets is not None
    frequencies = (
        torch.arange(config.fft_size, dtype=dtype, device=device) - config.fft_size // 2
    ) * (config.sample_rate_hz / config.fft_size)
    return UmaReferenceResult(
        initial,
        UmaCir(offsets, torch.stack(all_cir, dim=-1)),
        torch.stack(all_cfr, dim=-1),
        frequencies,
        version,
    )
