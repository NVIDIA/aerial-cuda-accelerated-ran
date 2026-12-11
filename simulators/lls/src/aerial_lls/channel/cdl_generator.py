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

"""Python translation of ``nr_matlab/channel/genCDL2.m``."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from scipy.signal import firwin

from aerial_lls.channel.cdl_legacy import _matlab_randperm, _matlab_round
from aerial_lls.channel.cdl_parameters import CDL_PARAM
from aerial_lls.runtime.host_snapshot import lazy_numpy
from aerial_lls.runtime.numerical_policy import (
    active_dtype_policy,
    active_fidelity_mode,
    resolve_device,
)

from ._cdl_realization_inputs import (
    _CdlAntennaGeometry,
    _CdlClusterParameters,
    _CdlLosAngles,
    _CdlMotion,
    _CdlPolarizedArrays,
    _CdlRayInitialization,
    _CdlSamplingLayout,
)

_RAY_OFFSET_ANGLES = np.asarray(
    [
        0.0447,
        -0.0447,
        0.1413,
        -0.1413,
        0.2492,
        -0.2492,
        0.3715,
        -0.3715,
        0.5129,
        -0.5129,
        0.6797,
        -0.6797,
        0.8844,
        -0.8844,
        1.1481,
        -1.1481,
        1.5195,
        -1.5195,
        2.1551,
        -2.1551,
    ],
    dtype=np.float64,
)


def genCDL2(Chan, SysPar):
    """Generate a custom 3GPP TR 38.901 CDL channel realization.

    The public interface and MATLAB-visible fields match ``genCDL2.m``.
    In addition to the legacy batched ``chanMatrix``, the returned channel
    retains physical-ray coefficients, Doppler frequencies, and fixed-delay
    filters for :func:`fadingChanCDL2`.
    """

    device = resolve_device()
    return _gen_cdl2(
        Chan,
        SysPar,
        torch_device=device if device.type == "cuda" else None,
    )


def genCDL2_torch(Chan, SysPar, *, device=None):
    """Generate a CDL2 realization with Torch numerical kernels.

    This explicit entry point supports focused CPU/CUDA differential testing.
    Normal simulator dispatch selects it only for the CUDA execution lane.
    """

    selected_device = torch.device(device) if device is not None else resolve_device()
    return _gen_cdl2(Chan, SysPar, torch_device=selected_device)


def _derive_cdl2_fractional_delay_filters(Chan, path_delays, t_samp):
    """Resolve the selected fractional-delay method and construct its existing path filters."""
    fractional_delay_method = str(
        getattr(Chan, "CDL2_fractionalDelayMethod", "matlab")
    ).lower()
    delay_samples = path_delays / t_samp
    if fractional_delay_method == "matlab":
        (path_fir_indices, path_fir_weights, len_fir) = (
            _build_matlab_compatible_delay_filters(delay_samples)
        )
    elif fractional_delay_method == "lagrange":
        interpolation_order = _get_optional_scalar(Chan, "CDL2_fractionalDelayOrder", 8)
        if (
            interpolation_order != round(interpolation_order)
            or interpolation_order < 2
            or int(round(interpolation_order)) % 2
        ):
            raise ValueError(
                "CDL2_fractionalDelayOrder must be a positive even integer >= 2."
            )
        (path_fir_indices, path_fir_weights, len_fir) = _build_lagrange_delay_filters(
            delay_samples, int(round(interpolation_order))
        )
    else:
        raise ValueError("CDL2_fractionalDelayMethod must be 'matlab' or 'lagrange'.")
    return (path_fir_indices, path_fir_weights, len_fir)


def _derive_cdl2_channel_sample_times(
    Chan, SysPar, doppler_hz, f_samp, len_samp, t_samp
):
    """Resolve the update rate and derive the existing batch size, count, and sample times."""
    if hasattr(Chan, "CDL2_updateRateHz"):
        requested_update_rate = _get_optional_scalar(Chan, "CDL2_updateRateHz", 0)
    elif Chan.CDL_updateRateType == "perSymbol":
        requested_update_rate = (
            1000.0 * SysPar.carrier.N_slot_frame_mu * SysPar.carrier.N_symb_slot
        )
    else:
        requested_update_rate = max(15000.0, 100.0 * abs(doppler_hz))
    if requested_update_rate <= 0:
        raise ValueError("CDL2_updateRateHz must be positive.")
    n_batch_samp = max(1, int(_matlab_round(f_samp / requested_update_rate)))
    n_batch = math.ceil(len_samp / n_batch_samp)
    time_seq = np.arange(n_batch, dtype=np.float64) * n_batch_samp * t_samp
    return (n_batch_samp, n_batch, time_seq)


def _validate_cdl2_link_antenna_counts(Chan, num_bs_ant, num_ue_ant) -> None:
    """Check the selected link direction and its declared antenna counts against the array geometry."""
    direction = str(Chan.link_direction).lower()
    if direction == "downlink":
        (geometry_input_ant, geometry_output_ant) = (num_bs_ant, num_ue_ant)
    elif direction == "uplink":
        (geometry_input_ant, geometry_output_ant) = (num_ue_ant, num_bs_ant)
    else:
        raise ValueError("Chan.link_direction must be Downlink or Uplink.")
    if (
        hasattr(Chan, "Nin")
        and hasattr(Chan, "Nout")
        and (
            int(Chan.Nin) != geometry_input_ant or int(Chan.Nout) != geometry_output_ant
        )
    ):
        raise ValueError(
            "CDL array geometry yields "
            f"{geometry_input_ant} input and {geometry_output_ant} output antennas, "
            f"but Chan.Nin={Chan.Nin} and Chan.Nout={Chan.Nout}."
        )


def _resolve_cdl2_los_initial_phase(Chan, los_path_index, stream):
    """Resolve the LOS phase from its explicit scalar or the current channel RNG stream."""
    los_initial_phase = 0.0
    if los_path_index is not None:
        if hasattr(Chan, "CDL2_LOSInitialPhase"):
            los_initial_phase = (
                _get_optional_scalar(Chan, "CDL2_LOSInitialPhase", 0) * np.pi / 180.0
            )
        elif hasattr(Chan, "CDL2_InitialPhases"):
            raise ValueError(
                "CDL2_LOSInitialPhase is required for deterministic LOS realizations."
            )
        else:
            los_initial_phase = 2.0 * np.pi * (_draw_uniforms(stream, 1)[0] - 0.5)
    return los_initial_phase


def _accumulate_cdl2_path_filter_samples(
    path_fir_indices,
    path_index,
    path_fir_weights,
    h,
    ue_index,
    bs_index,
    path_coefficient,
) -> None:
    """Accumulate one weighted path coefficient into each of its FIR taps for this antenna pair."""
    for fir_index, weight in zip(
        path_fir_indices[path_index], path_fir_weights[path_index]
    ):
        h[ue_index, bs_index, fir_index, :] += weight * path_coefficient


def _resolve_explicit_cdl_ray_coupling(Chan, num_clusters, num_rays):
    """Validate the toolbox ray permutations and map them into the four internal angle orders."""
    toolbox_coupling = np.asarray(Chan.CDL2_RayCoupling, dtype=np.float64)
    expected_shape = (num_clusters, num_rays, 3)
    if toolbox_coupling.shape != expected_shape or not np.all(
        np.isfinite(toolbox_coupling)
    ):
        raise ValueError("CDL2_RayCoupling must be a finite N-by-20-by-3 array.")
    ray_coupling = np.zeros((4, num_clusters, num_rays), dtype=np.int64)
    reference = np.arange(1, num_rays + 1, dtype=np.int64)
    for path_index in range(num_clusters):
        integer_coupling = toolbox_coupling[path_index].astype(np.int64)
        if not np.array_equal(integer_coupling, toolbox_coupling[path_index]):
            raise ValueError("CDL2_RayCoupling indices must be integers.")
        for coupling_type in range(3):
            if not np.array_equal(
                np.sort(integer_coupling[:, coupling_type]), reference
            ):
                raise ValueError(
                    "Every CDL2_RayCoupling row must be a permutation of 1:20."
                )
        idx_aod = reference
        idx_aoa = integer_coupling[:, 0]
        idx_zod = integer_coupling[:, 2]
        zod_to_zoa = integer_coupling[:, 1]
        idx_zoa = zod_to_zoa[idx_zod - 1]
        ray_coupling[:, path_index, :] = (
            np.vstack((idx_aod, idx_aoa, idx_zod, idx_zoa)) - 1
        )
    return ray_coupling


def _validate_cdl_profile_tables(dpa, pcp, los_path_index) -> None:
    """Validate the resolved delay-power-angle table, path parameters, and optional LOS path index."""
    if dpa.ndim != 2 or dpa.shape[1] != 6 or dpa.shape[0] == 0:
        raise ValueError("CDL DPA must be a nonempty N-by-6 matrix.")
    if pcp.size < 5 or not np.all(np.isfinite(pcp)):
        raise ValueError(
            "CDL PCP must contain finite [cASA cASD cZSA cZSD XPR] values."
        )
    if np.any(dpa[:, 0] < 0) or not np.all(np.isfinite(dpa)):
        raise ValueError(
            "CDL DPA delays must be nonnegative and all values must be finite."
        )
    if los_path_index is not None and (not 0 <= los_path_index < dpa.shape[0]):
        raise ValueError("CDL_LOSPathIndex is outside the CDL DPA table.")


def _resolve_cdl_array_dimensions_and_spacing(
    array_size, array_spacing, polarization_angles
):
    """Resolve and validate three- or five-element panel dimensions, spacings, and polarization counts."""
    if array_size.size == 3:
        num_panel_rows = num_panel_columns = 1
        (num_rows, num_columns, num_polarizations) = array_size
        if array_spacing.size != 2:
            raise ValueError(
                "A 3-element array size requires [vertical horizontal] spacing."
            )
        panel_horizontal_spacing = panel_vertical_spacing = 0.0
        (vertical_spacing, horizontal_spacing) = array_spacing
    elif array_size.size == 5:
        (
            num_panel_rows,
            num_panel_columns,
            num_rows,
            num_columns,
            num_polarizations,
        ) = array_size
        if array_spacing.size != 4:
            raise ValueError(
                "A 5-element array size requires [panelHorizontal panelVertical horizontal vertical] spacing."
            )
        (
            panel_horizontal_spacing,
            panel_vertical_spacing,
            horizontal_spacing,
            vertical_spacing,
        ) = array_spacing
    else:
        raise ValueError("Antenna array size must contain either 3 or 5 elements.")
    dimensions = np.asarray(
        [num_panel_rows, num_panel_columns, num_rows, num_columns, num_polarizations]
    )
    if np.any(dimensions < 1) or np.any(dimensions != np.round(dimensions)):
        raise ValueError("Antenna array dimensions must be positive integers.")
    dimensions = dimensions.astype(int)
    if polarization_angles.size < dimensions[4]:
        raise ValueError(
            "One polarization angle is required for every polarization element."
        )
    return (
        dimensions,
        panel_horizontal_spacing,
        panel_vertical_spacing,
        horizontal_spacing,
        vertical_spacing,
    )


def _publish_cdl2_numpy_channel(
    Chan,
    h,
    ray_initial_downlink,
    save_path_gains,
    path_gains_downlink,
    len_fir,
    n_batch_samp,
    path_filters,
    ray_doppler_hz,
):
    """Publish the resolved NumPy channel orientation, optional path gains, FIR metadata, and ray coefficients."""
    if str(Chan.link_direction).lower() == "downlink":
        Chan.chanMatrix = np.transpose(h, (1, 0, 2, 3))
        Chan.CDL2_rayInitialCoefficients = ray_initial_downlink
        if save_path_gains:
            Chan.CDL2_pathGains = path_gains_downlink
    elif str(Chan.link_direction).lower() == "uplink":
        Chan.chanMatrix = h
        Chan.CDL2_rayInitialCoefficients = np.transpose(
            ray_initial_downlink, (0, 1, 3, 2)
        )
        if save_path_gains:
            Chan.CDL2_pathGains = np.transpose(path_gains_downlink, (0, 1, 3, 2))
    else:
        raise ValueError("Chan.link_direction must be Downlink or Uplink.")
    Chan.lenFir = len_fir
    Chan.NbatchSamp = n_batch_samp
    Chan.CDL2_pathFilters = path_filters
    Chan.CDL2_rayDopplerHz = ray_doppler_hz
    Chan.CDL2_runtimeModel = "continuous-rays"
    return Chan


def _record_cdl2_first_pair_doppler(
    bs_index, ue_index, ray_doppler_hz, path_index, path_ray_doppler
) -> None:
    """Record each path Doppler vector once, using the first base-station and UE antenna pair."""
    if bs_index == 0 and ue_index == 0:
        ray_doppler_hz[path_index, :] = path_ray_doppler


def _gen_cdl2(Chan, SysPar, *, torch_device):
    _validate_required_inputs(Chan, SysPar)

    delay_profile = str(Chan.DelayProfile)
    delay_spread = float(Chan.DelaySpread)
    doppler_hz = float(Chan.MaximumDopplerShift)
    f_samp = float(Chan.f_samp)
    t_samp = float(Chan.T_samp)
    n_frame = float(SysPar.SimCtrl.N_frame)
    len_samp = int(_matlab_round(n_frame * 10e-3 * f_samp))

    dpa, pcp, los_path_index = _load_profile(Chan, delay_profile)
    path_delays = dpa[:, 0] * delay_spread
    average_path_gains = dpa[:, 1]
    angles_aoa = dpa[:, 2]
    angles_aod = dpa[:, 3]
    angles_zoa = dpa[:, 4]
    angles_zod = dpa[:, 5]
    c_asa, c_asd, c_zsa, c_zsd, xpr_db = pcp[:5]

    num_clusters = path_delays.size
    num_rays = _RAY_OFFSET_ANGLES.size
    path_power = 10.0 ** (average_path_gains / 10.0)
    path_power /= np.sum(path_power)

    path_fir_indices, path_fir_weights, len_fir = _derive_cdl2_fractional_delay_filters(
        Chan, path_delays, t_samp
    )

    n_batch_samp, n_batch, time_seq = _derive_cdl2_channel_sample_times(
        Chan=Chan,
        SysPar=SysPar,
        doppler_hz=doppler_hz,
        f_samp=f_samp,
        len_samp=len_samp,
        t_samp=t_samp,
    )

    ue_ant_locs, ue_ant_polar_angles = _build_array_geometry(
        Chan.UE_AntArraySize,
        Chan.UE_AntSpacing,
        Chan.UE_AntPolarizationAngles,
    )
    bs_ant_locs, bs_ant_polar_angles = _build_array_geometry(
        Chan.gNB_AntArraySize,
        Chan.gNB_AntSpacing,
        Chan.gNB_AntPolarizationAngles,
    )
    num_ue_ant = ue_ant_locs.shape[1]
    num_bs_ant = bs_ant_locs.shape[1]
    _validate_cdl2_link_antenna_counts(Chan, num_bs_ant, num_ue_ant)

    stream = getattr(SysPar.SimCtrl, "matlabRngStream", None)
    initial_phases, ray_coupling = _resolve_random_state(
        Chan=Chan, num_clusters=num_clusters, num_rays=num_rays, stream=stream
    )

    velocity_direction = np.asarray(
        getattr(Chan, "UE_VelocityDirection", [90.0, 0.0]), dtype=np.float64
    ).reshape(-1)
    if velocity_direction.size != 2:
        raise ValueError("UE_VelocityDirection must be [zenith, azimuth] in degrees.")
    velocity_unit_vector = _spherical_unit_vector(
        velocity_direction[1], velocity_direction[0]
    )

    kappa_inv_sqrt = 10.0 ** (-xpr_db / 20.0)
    h = np.zeros((num_ue_ant, num_bs_ant, len_fir, n_batch), dtype=np.complex128)
    path_filters = np.zeros((len_fir, num_clusters), dtype=np.complex128)
    for path_index, (indices, weights) in enumerate(
        zip(path_fir_indices, path_fir_weights)
    ):
        path_filters[indices, path_index] = weights

    ray_initial_downlink = np.zeros(
        (num_clusters, num_rays, num_bs_ant, num_ue_ant),
        dtype=np.complex128,
    )
    ray_doppler_hz = np.zeros((num_clusters, num_rays), dtype=np.float64)
    save_path_gains_value = np.asarray(getattr(Chan, "CDL2_savePathGains", False))
    save_path_gains = save_path_gains_value.size == 1 and bool(
        save_path_gains_value.reshape(-1)[0]
    )
    if save_path_gains:
        path_gains_downlink = np.zeros(
            (n_batch, num_clusters, num_bs_ant, num_ue_ant),
            dtype=np.complex128,
        )

    los_initial_phase = _resolve_cdl2_los_initial_phase(Chan, los_path_index, stream)

    clusters = _CdlClusterParameters(
        powers=path_power,
        azimuth_departure_degrees=angles_aod,
        azimuth_arrival_degrees=angles_aoa,
        zenith_departure_degrees=angles_zod,
        zenith_arrival_degrees=angles_zoa,
        azimuth_departure_spread_degrees=c_asd,
        azimuth_arrival_spread_degrees=c_asa,
        zenith_departure_spread_degrees=c_zsd,
        zenith_arrival_spread_degrees=c_zsa,
        inverse_sqrt_cross_polarization_ratio=kappa_inv_sqrt,
    )
    initialization = _CdlRayInitialization(
        phase_radians=initial_phases,
        ray_coupling=ray_coupling,
        los_path_index=los_path_index,
        los_phase_radians=los_initial_phase,
    )
    sampling = _CdlSamplingLayout(
        path_filters=path_filters,
        fir_length=len_fir,
        batch_samples=n_batch_samp,
        time_seconds=time_seq,
    )
    motion = _CdlMotion(
        velocity_direction=velocity_unit_vector,
        doppler_hz=doppler_hz,
    )

    if torch_device is not None:
        geometry = _CdlAntennaGeometry(
            bs_positions=bs_ant_locs,
            ue_positions=ue_ant_locs,
            bs_polarization_degrees=bs_ant_polar_angles,
            ue_polarization_degrees=ue_ant_polar_angles,
        )
        return _generate_cdl2_realization(
            Chan=Chan,
            save_path_gains=save_path_gains,
            device=torch_device,
            geometry=geometry,
            clusters=clusters,
            initialization=initialization,
            sampling=sampling,
            motion=motion,
        )

    for ue_index in range(num_ue_ant):
        rx_position = ue_ant_locs[:, ue_index]
        ue_slant_angle = ue_ant_polar_angles[ue_index]
        for bs_index in range(num_bs_ant):
            tx_position = bs_ant_locs[:, bs_index]
            bs_slant_angle = bs_ant_polar_angles[bs_index]
            for path_index in range(num_clusters):
                if path_index == los_path_index:
                    path_coefficient, initial_ray_coefficient, ray_doppler = (
                        _generate_cdl_los_coefficients(
                            path_index=path_index,
                            bs_pattern=Chan.gNB_AntPattern,
                            ue_pattern=Chan.UE_AntPattern,
                            bs_slant_angle=bs_slant_angle,
                            ue_slant_angle=ue_slant_angle,
                            tx_position=tx_position,
                            rx_position=rx_position,
                            clusters=clusters,
                            initialization=initialization,
                            sampling=sampling,
                            motion=motion,
                        )
                    )
                    ray_initial = np.zeros(num_rays, dtype=np.complex128)
                    path_ray_doppler = np.zeros(num_rays, dtype=np.float64)
                    ray_initial[0] = initial_ray_coefficient
                    path_ray_doppler[0] = ray_doppler
                else:
                    path_coefficient, ray_initial, path_ray_doppler = (
                        _generate_cdl_diffuse_coefficients(
                            path_index=path_index,
                            bs_pattern=Chan.gNB_AntPattern,
                            ue_pattern=Chan.UE_AntPattern,
                            bs_slant_angle=bs_slant_angle,
                            ue_slant_angle=ue_slant_angle,
                            tx_position=tx_position,
                            rx_position=rx_position,
                            clusters=clusters,
                            initialization=initialization,
                            sampling=sampling,
                            motion=motion,
                        )
                    )
                    path_coefficient /= np.sqrt(num_rays)
                    ray_initial /= np.sqrt(num_rays)

                power_scale = np.sqrt(path_power[path_index])
                path_coefficient *= power_scale
                ray_initial *= power_scale
                ray_initial_downlink[path_index, :, bs_index, ue_index] = ray_initial
                _record_cdl2_first_pair_doppler(
                    bs_index=bs_index,
                    ue_index=ue_index,
                    ray_doppler_hz=ray_doppler_hz,
                    path_index=path_index,
                    path_ray_doppler=path_ray_doppler,
                )
                if save_path_gains:
                    path_gains_downlink[:, path_index, bs_index, ue_index] = (
                        path_coefficient
                    )
                _accumulate_cdl2_path_filter_samples(
                    path_fir_indices=path_fir_indices,
                    path_index=path_index,
                    path_fir_weights=path_fir_weights,
                    h=h,
                    ue_index=ue_index,
                    bs_index=bs_index,
                    path_coefficient=path_coefficient,
                )

    return _publish_cdl2_numpy_channel(
        Chan=Chan,
        h=h,
        ray_initial_downlink=ray_initial_downlink,
        save_path_gains=save_path_gains,
        path_gains_downlink=path_gains_downlink if save_path_gains else None,
        len_fir=len_fir,
        n_batch_samp=n_batch_samp,
        path_filters=path_filters,
        ray_doppler_hz=ray_doppler_hz,
    )


def _generate_cdl2_torch(
    *,
    Chan,
    path_power,
    path_filters,
    len_fir,
    n_batch_samp,
    time_seq,
    ue_ant_locs,
    ue_ant_polar_angles,
    bs_ant_locs,
    bs_ant_polar_angles,
    initial_phases,
    ray_coupling,
    velocity_unit_vector,
    doppler_hz,
    kappa_inv_sqrt,
    angles_aod,
    angles_aoa,
    angles_zod,
    angles_zoa,
    c_asd,
    c_asa,
    c_zsd,
    c_zsa,
    los_path_index,
    los_initial_phase,
    save_path_gains,
    device,
):
    """Vectorized Torch realization matching the LLS CDL2 equations."""

    policy = active_dtype_policy()
    real_dtype = policy.real
    complex_dtype = policy.complex

    offsets = torch.as_tensor(_RAY_OFFSET_ANGLES, dtype=real_dtype, device=device)
    coupling = torch.as_tensor(ray_coupling, dtype=torch.int64, device=device)
    cluster_aod = torch.as_tensor(angles_aod, dtype=real_dtype, device=device)
    cluster_aoa = torch.as_tensor(angles_aoa, dtype=real_dtype, device=device)
    cluster_zod = torch.as_tensor(angles_zod, dtype=real_dtype, device=device)
    cluster_zoa = torch.as_tensor(angles_zoa, dtype=real_dtype, device=device)

    ray_aod = cluster_aod[:, None] + float(c_asd) * offsets[coupling[0]]
    ray_aoa = cluster_aoa[:, None] + float(c_asa) * offsets[coupling[1]]
    ray_zod = cluster_zod[:, None] + float(c_zsd) * offsets[coupling[2]]
    ray_zoa = cluster_zoa[:, None] + float(c_zsa) * offsets[coupling[3]]
    ray_aod, ray_zod = _normalize_spherical_angles_torch(ray_aod, ray_zod)
    ray_aoa, ray_zoa = _normalize_spherical_angles_torch(ray_aoa, ray_zoa)

    rx_direction = _spherical_unit_vector_torch(ray_aoa, ray_zoa)
    tx_direction = _spherical_unit_vector_torch(ray_aod, ray_zod)
    rx_amplitude = _field_amplitude_torch(Chan.UE_AntPattern, ray_zoa, ray_aoa)
    tx_amplitude = _field_amplitude_torch(Chan.gNB_AntPattern, ray_zod, ray_aod)
    ue_slant = torch.deg2rad(
        torch.as_tensor(ue_ant_polar_angles, dtype=real_dtype, device=device)
    )
    bs_slant = torch.deg2rad(
        torch.as_tensor(bs_ant_polar_angles, dtype=real_dtype, device=device)
    )
    rx_field = torch.stack(
        (
            rx_amplitude[..., None] * torch.cos(ue_slant),
            rx_amplitude[..., None] * torch.sin(ue_slant),
        ),
        dim=-1,
    )
    tx_field = torch.stack(
        (
            tx_amplitude[..., None] * torch.cos(bs_slant),
            tx_amplitude[..., None] * torch.sin(bs_slant),
        ),
        dim=-1,
    )

    phases = torch.as_tensor(initial_phases, dtype=real_dtype, device=device)
    phase_terms = torch.exp(1j * phases).to(complex_dtype)
    polarization = torch.empty(
        (*phases.shape[:2], 2, 2), dtype=complex_dtype, device=device
    )
    polarization[..., 0, 0] = phase_terms[..., 0]
    polarization[..., 0, 1] = float(kappa_inv_sqrt) * phase_terms[..., 1]
    polarization[..., 1, 0] = float(kappa_inv_sqrt) * phase_terms[..., 2]
    polarization[..., 1, 1] = phase_terms[..., 3]
    field_term = torch.einsum(
        "crui,crij,crbj->crbu",
        rx_field.to(complex_dtype),
        polarization,
        tx_field.to(complex_dtype),
    )

    ue_positions = torch.as_tensor(ue_ant_locs, dtype=real_dtype, device=device)
    bs_positions = torch.as_tensor(bs_ant_locs, dtype=real_dtype, device=device)
    rx_spatial = torch.exp(
        1j * 2.0 * math.pi * torch.einsum("crd,du->cru", rx_direction, ue_positions)
    ).to(complex_dtype)
    tx_spatial = torch.exp(
        1j * 2.0 * math.pi * torch.einsum("crd,db->crb", tx_direction, bs_positions)
    ).to(complex_dtype)
    ray_initial_downlink = (
        field_term * rx_spatial[:, :, None, :] * tx_spatial[:, :, :, None]
    )
    velocity = torch.as_tensor(velocity_unit_vector, dtype=real_dtype, device=device)
    ray_doppler_hz = torch.einsum("crd,d->cr", rx_direction, velocity) * float(
        doppler_hz
    )

    num_rays = int(_RAY_OFFSET_ANGLES.size)
    ray_initial_downlink = ray_initial_downlink / math.sqrt(num_rays)
    if los_path_index is not None:
        los_angles = _CdlLosAngles(
            azimuth_departure_degrees=cluster_aod[los_path_index],
            azimuth_arrival_degrees=cluster_aoa[los_path_index],
            zenith_departure_degrees=cluster_zod[los_path_index],
            zenith_arrival_degrees=cluster_zoa[los_path_index],
        )
        los_arrays = _CdlPolarizedArrays(
            bs_pattern=Chan.gNB_AntPattern,
            ue_pattern=Chan.UE_AntPattern,
            bs_slant_radians=bs_slant,
            ue_slant_radians=ue_slant,
            bs_positions=bs_positions,
            ue_positions=ue_positions,
        )
        los_motion = _CdlMotion(
            velocity_direction=velocity,
            doppler_hz=doppler_hz,
        )
        los_ray, los_doppler = _generate_cdl_los_tensor_coefficients(
            initial_phase=los_initial_phase,
            real_dtype=real_dtype,
            complex_dtype=complex_dtype,
            device=device,
            angles=los_angles,
            arrays=los_arrays,
            motion=los_motion,
        )
        ray_initial_downlink[los_path_index] = 0
        ray_initial_downlink[los_path_index, 0] = los_ray
        ray_doppler_hz[los_path_index] = 0
        ray_doppler_hz[los_path_index, 0] = los_doppler

    power_scale = torch.sqrt(
        torch.as_tensor(path_power, dtype=real_dtype, device=device)
    )
    ray_initial_downlink = ray_initial_downlink * power_scale[:, None, None, None]
    sample_times = torch.as_tensor(time_seq, dtype=real_dtype, device=device)
    phasors = torch.exp(
        1j * 2.0 * math.pi * sample_times[:, None, None] * ray_doppler_hz[None, :, :]
    ).to(complex_dtype)
    path_gains_downlink = torch.einsum("tcr,crbu->tcbu", phasors, ray_initial_downlink)
    filters = torch.as_tensor(path_filters, dtype=complex_dtype, device=device)
    h = torch.einsum("fc,tcbu->ubft", filters, path_gains_downlink)

    direction = str(Chan.link_direction).lower()
    if direction == "downlink":
        matrix = h.permute(1, 0, 2, 3).contiguous()
        ray_initial = ray_initial_downlink
        retained_path_gains = path_gains_downlink
    elif direction == "uplink":
        matrix = h.contiguous()
        ray_initial = ray_initial_downlink.permute(0, 1, 3, 2).contiguous()
        retained_path_gains = path_gains_downlink.permute(0, 1, 3, 2).contiguous()
    else:
        raise ValueError("Chan.link_direction must be Downlink or Uplink.")

    Chan.chanMatrix_torch = matrix
    Chan.CDL2_pathFilters_torch = filters
    Chan.CDL2_rayInitialCoefficients_torch = ray_initial
    Chan.CDL2_rayDopplerHz_torch = ray_doppler_hz
    lazy_host = active_fidelity_mode() == "fast"
    Chan.chanMatrix = lazy_numpy(matrix, enabled=lazy_host)
    Chan.CDL2_pathFilters = lazy_numpy(filters, enabled=lazy_host)
    Chan.CDL2_rayInitialCoefficients = lazy_numpy(ray_initial, enabled=lazy_host)
    Chan.CDL2_rayDopplerHz = lazy_numpy(ray_doppler_hz, enabled=lazy_host)
    if save_path_gains:
        Chan.CDL2_pathGains_torch = retained_path_gains
        Chan.CDL2_pathGains = lazy_numpy(retained_path_gains, enabled=lazy_host)
    Chan.lenFir = int(len_fir)
    Chan.NbatchSamp = int(n_batch_samp)
    Chan.CDL2_runtimeModel = "continuous-rays"
    return Chan


def _normalize_spherical_angles_torch(azimuth, zenith):
    zenith = torch.remainder(zenith, 360.0)
    reflected = zenith > 180.0
    zenith = torch.where(reflected, 360.0 - zenith, zenith)
    azimuth = torch.where(reflected, azimuth + 180.0, azimuth)
    azimuth = torch.remainder(azimuth + 180.0, 360.0) - 180.0
    return azimuth, zenith


def _spherical_unit_vector_torch(azimuth, zenith):
    azimuth_rad = torch.deg2rad(azimuth)
    zenith_rad = torch.deg2rad(zenith)
    return torch.stack(
        (
            torch.sin(zenith_rad) * torch.cos(azimuth_rad),
            torch.sin(zenith_rad) * torch.sin(azimuth_rad),
            torch.cos(zenith_rad),
        ),
        dim=-1,
    )


def _field_amplitude_torch(antenna_pattern, zenith, azimuth):
    pattern = str(antenna_pattern)
    if pattern == "isotropic":
        return torch.ones_like(zenith)
    if pattern != "38.901":
        raise ValueError(f"Unsupported antenna pattern: {antenna_pattern}.")
    vertical = -torch.minimum(
        12.0 * ((zenith - 90.0) / 65.0) ** 2,
        torch.full_like(zenith, 30.0),
    )
    horizontal = -torch.minimum(
        12.0 * (azimuth / 65.0) ** 2,
        torch.full_like(azimuth, 30.0),
    )
    attenuation = -torch.minimum(
        -(vertical + horizontal), torch.full_like(zenith, 30.0)
    )
    return torch.sqrt(torch.pow(10.0, (8.0 + attenuation) / 10.0))


def _generate_los_path_torch(
    *,
    ray_aod,
    ray_aoa,
    ray_zod,
    ray_zoa,
    bs_pattern,
    ue_pattern,
    bs_slant,
    ue_slant,
    bs_positions,
    ue_positions,
    velocity,
    doppler_hz,
    initial_phase,
    real_dtype,
    complex_dtype,
    device,
):
    ray_aod, ray_zod = _normalize_spherical_angles_torch(ray_aod, ray_zod)
    ray_aoa, ray_zoa = _normalize_spherical_angles_torch(ray_aoa, ray_zoa)
    rx_direction = _spherical_unit_vector_torch(ray_aoa, ray_zoa)
    tx_direction = _spherical_unit_vector_torch(ray_aod, ray_zod)
    rx_amplitude = _field_amplitude_torch(ue_pattern, ray_zoa, ray_aoa)
    tx_amplitude = _field_amplitude_torch(bs_pattern, ray_zod, ray_aod)
    rx_field = torch.stack(
        (rx_amplitude * torch.cos(ue_slant), rx_amplitude * torch.sin(ue_slant)),
        dim=-1,
    )
    tx_field = torch.stack(
        (tx_amplitude * torch.cos(bs_slant), tx_amplitude * torch.sin(bs_slant)),
        dim=-1,
    )
    polarization = torch.tensor(
        [[1.0, 0.0], [0.0, -1.0]], dtype=real_dtype, device=device
    )
    field_term = torch.einsum("ui,ij,bj->bu", rx_field, polarization, tx_field)
    rx_spatial = torch.exp(
        1j * 2.0 * math.pi * torch.einsum("d,du->u", rx_direction, ue_positions)
    ).to(complex_dtype)
    tx_spatial = torch.exp(
        1j * 2.0 * math.pi * torch.einsum("d,db->b", tx_direction, bs_positions)
    ).to(complex_dtype)
    initial = field_term * tx_spatial[:, None] * rx_spatial[None, :]
    initial = initial * torch.exp(
        torch.tensor(1j * float(initial_phase), dtype=complex_dtype, device=device)
    )
    ray_doppler = torch.dot(rx_direction, velocity) * float(doppler_hz)
    return initial, ray_doppler


def _resolve_random_state(Chan, num_clusters, num_rays, stream):
    if hasattr(Chan, "CDL2_InitialPhases"):
        initial_phases_deg = np.asarray(Chan.CDL2_InitialPhases, dtype=np.float64)
        expected_shape = (num_clusters, num_rays, 4)
        if initial_phases_deg.shape != expected_shape or not np.all(
            np.isfinite(initial_phases_deg)
        ):
            raise ValueError("CDL2_InitialPhases must be a finite N-by-20-by-4 array.")
        initial_phases = np.deg2rad(initial_phases_deg)
    else:
        initial_phases = (
            2.0
            * np.pi
            * (
                _draw_uniforms(stream, num_clusters * num_rays * 4).reshape(
                    (num_clusters, num_rays, 4), order="F"
                )
                - 0.5
            )
        )

    if hasattr(Chan, "CDL2_RayCoupling"):
        ray_coupling = _resolve_explicit_cdl_ray_coupling(Chan, num_clusters, num_rays)
    else:
        ray_coupling = np.zeros((4, num_clusters, num_rays), dtype=np.int64)
        for path_index in range(num_clusters):
            for angle_type in range(4):
                ray_coupling[angle_type, path_index, :] = _matlab_randperm(
                    stream, num_rays
                )
    return initial_phases, ray_coupling


def _generate_diffuse_cluster(
    path_index,
    ray_coupling,
    initial_phases,
    c_asd,
    c_asa,
    c_zsd,
    c_zsa,
    kappa_inv_sqrt,
    cluster_aod,
    cluster_aoa,
    cluster_zod,
    cluster_zoa,
    bs_pattern,
    ue_pattern,
    bs_slant_angle,
    ue_slant_angle,
    tx_position,
    rx_position,
    velocity_unit_vector,
    doppler_hz,
    time_seq,
):
    num_rays = _RAY_OFFSET_ANGLES.size
    path_coefficient = np.zeros(time_seq.size, dtype=np.complex128)
    ray_initial = np.zeros(num_rays, dtype=np.complex128)
    ray_doppler_hz = np.zeros(num_rays, dtype=np.float64)
    idx_asd, idx_asa, idx_zsd, idx_zsa = ray_coupling[:, path_index, :]

    for ray_index in range(num_rays):
        ray_aod = cluster_aod + c_asd * _RAY_OFFSET_ANGLES[idx_asd[ray_index]]
        ray_aoa = cluster_aoa + c_asa * _RAY_OFFSET_ANGLES[idx_asa[ray_index]]
        ray_zod = cluster_zod + c_zsd * _RAY_OFFSET_ANGLES[idx_zsd[ray_index]]
        ray_zoa = cluster_zoa + c_zsa * _RAY_OFFSET_ANGLES[idx_zsa[ray_index]]
        ray_aod, ray_zod = _normalize_spherical_angles(ray_aod, ray_zod)
        ray_aoa, ray_zoa = _normalize_spherical_angles(ray_aoa, ray_zoa)

        rx_theta, rx_phi = _calc_field(
            antenna_pattern=ue_pattern,
            zenith=ray_zoa,
            azimuth=ray_aoa,
            slant_angle=ue_slant_angle,
        )
        tx_theta, tx_phi = _calc_field(
            antenna_pattern=bs_pattern,
            zenith=ray_zod,
            azimuth=ray_aod,
            slant_angle=bs_slant_angle,
        )
        phase = initial_phases[path_index, ray_index, :]
        polarization = np.asarray(
            [
                [np.exp(1j * phase[0]), kappa_inv_sqrt * np.exp(1j * phase[1])],
                [kappa_inv_sqrt * np.exp(1j * phase[2]), np.exp(1j * phase[3])],
            ],
            dtype=np.complex128,
        )
        rx_direction = _spherical_unit_vector(ray_aoa, ray_zoa)
        tx_direction = _spherical_unit_vector(ray_aod, ray_zod)
        field_term = (
            np.asarray([rx_theta, rx_phi])
            @ polarization
            @ np.asarray([tx_theta, tx_phi])
        )
        rx_spatial_term = np.exp(1j * 2.0 * np.pi * (rx_direction @ rx_position))
        tx_spatial_term = np.exp(1j * 2.0 * np.pi * (tx_direction @ tx_position))
        ray_initial[ray_index] = field_term * rx_spatial_term * tx_spatial_term
        ray_doppler_hz[ray_index] = (rx_direction @ velocity_unit_vector) * doppler_hz
        path_coefficient += ray_initial[ray_index] * np.exp(
            1j * 2.0 * np.pi * ray_doppler_hz[ray_index] * time_seq
        )
    return path_coefficient, ray_initial, ray_doppler_hz


def _generate_los_path(
    ray_aod,
    ray_aoa,
    ray_zod,
    ray_zoa,
    bs_pattern,
    ue_pattern,
    bs_slant_angle,
    ue_slant_angle,
    tx_position,
    rx_position,
    velocity_unit_vector,
    doppler_hz,
    time_seq,
    initial_phase,
):
    ray_aod, ray_zod = _normalize_spherical_angles(ray_aod, ray_zod)
    ray_aoa, ray_zoa = _normalize_spherical_angles(ray_aoa, ray_zoa)
    rx_theta, rx_phi = _calc_field(
        antenna_pattern=ue_pattern,
        zenith=ray_zoa,
        azimuth=ray_aoa,
        slant_angle=ue_slant_angle,
    )
    tx_theta, tx_phi = _calc_field(
        antenna_pattern=bs_pattern,
        zenith=ray_zod,
        azimuth=ray_aod,
        slant_angle=bs_slant_angle,
    )
    los_polarization = np.asarray([[1.0, 0.0], [0.0, -1.0]])
    rx_direction = _spherical_unit_vector(ray_aoa, ray_zoa)
    tx_direction = _spherical_unit_vector(ray_aod, ray_zod)
    field_term = (
        np.asarray([rx_theta, rx_phi])
        @ los_polarization
        @ np.asarray([tx_theta, tx_phi])
    )
    ray_initial = (
        field_term
        * np.exp(1j * 2.0 * np.pi * (rx_direction @ rx_position))
        * np.exp(1j * 2.0 * np.pi * (tx_direction @ tx_position))
        * np.exp(1j * initial_phase)
    )
    ray_doppler_hz = (rx_direction @ velocity_unit_vector) * doppler_hz
    path_coefficient = ray_initial * np.exp(
        1j * 2.0 * np.pi * ray_doppler_hz * time_seq
    )
    return path_coefficient, ray_initial, ray_doppler_hz


def _load_profile(Chan, delay_profile):
    los_path_index = None
    if delay_profile == "CDL_customized":
        if not hasattr(Chan, "CDL_DPA") or not hasattr(Chan, "CDL_PCP"):
            raise ValueError("CDL_customized requires Chan.CDL_DPA and Chan.CDL_PCP.")
        dpa = np.asarray(Chan.CDL_DPA, dtype=np.float64)
        pcp = np.asarray(Chan.CDL_PCP, dtype=np.float64).reshape(-1)
        matlab_los_value = np.asarray(
            getattr(Chan, "CDL_LOSPathIndex", 0), dtype=np.float64
        )
        if matlab_los_value.size != 1:
            raise ValueError("CDL_LOSPathIndex must be a finite integer scalar.")
        matlab_los_index = float(matlab_los_value.reshape(-1)[0])
        if not np.isfinite(matlab_los_index) or matlab_los_index != round(
            matlab_los_index
        ):
            raise ValueError("CDL_LOSPathIndex must be a finite integer scalar.")
        if matlab_los_index:
            los_path_index = int(matlab_los_index) - 1
    elif delay_profile in {"CDL-A", "CDL-B", "CDL-C", "CDL-D", "CDL-E"}:
        suffix = delay_profile[-1]
        dpa = np.asarray(CDL_PARAM[f"DPA_{suffix}"], dtype=np.float64)
        pcp = np.asarray(CDL_PARAM[f"PCP_{suffix}"], dtype=np.float64).reshape(-1)
        if suffix in {"D", "E"}:
            los_path_index = 0
    else:
        raise ValueError(f"Unsupported CDL delay profile: {delay_profile}.")

    _validate_cdl_profile_tables(dpa, pcp, los_path_index)
    return dpa, pcp, los_path_index


def _build_array_geometry(array_size, array_spacing, polarization_angles):
    array_size = np.asarray(array_size, dtype=np.float64).reshape(-1)
    array_spacing = np.asarray(array_spacing, dtype=np.float64).reshape(-1)
    polarization_angles = np.asarray(polarization_angles, dtype=np.float64).reshape(-1)

    (
        dimensions,
        panel_horizontal_spacing,
        panel_vertical_spacing,
        horizontal_spacing,
        vertical_spacing,
    ) = _resolve_cdl_array_dimensions_and_spacing(
        array_size, array_spacing, polarization_angles
    )

    locations = []
    polar_angles = []
    for panel_column in range(dimensions[1]):
        for panel_row in range(dimensions[0]):
            for polarization in range(dimensions[4]):
                for column in range(dimensions[3]):
                    for row in range(dimensions[2]):
                        y = (
                            panel_column - (dimensions[1] - 1) / 2.0
                        ) * panel_horizontal_spacing + (
                            column - (dimensions[3] - 1) / 2.0
                        ) * horizontal_spacing
                        z = (
                            panel_row - (dimensions[0] - 1) / 2.0
                        ) * panel_vertical_spacing + (
                            row - (dimensions[2] - 1) / 2.0
                        ) * vertical_spacing
                        locations.append((0.0, y, z))
                        polar_angles.append(polarization_angles[polarization])
    return np.asarray(locations, dtype=np.float64).T, np.asarray(polar_angles)


def _build_matlab_compatible_delay_filters(delay_samples):
    num_phases = 50
    filter_length = 16
    filter_delay = 7
    # R2024a designMultirateFIR(50, 1, 8, 70) is an 800-tap,
    # gain-50 Kaiser-windowed Nyquist prototype.  MATLAB's Kaiser beta uses
    # 0.1102 * (Astop - 8.71) for this attenuation range.
    beta = 0.1102 * (70.0 - 8.71)
    prototype = (
        firwin(
            num_phases * filter_length + 1,
            1.0 / num_phases,
            window=("kaiser", beta),
            scale=False,
        )[:-1]
        * num_phases
    )
    polyphase_matrix = prototype.reshape((num_phases, -1), order="F")
    phase_grid = np.concatenate(
        ([0.0], np.arange(num_phases - 1, 0, -1) / num_phases, [1.0])
    )

    indices = []
    weights = []
    max_index = 0
    for delay in np.asarray(delay_samples, dtype=np.float64).reshape(-1):
        integer_delay = math.floor(delay)
        fractional_delay = delay % 1.0
        phase_index = int(np.argmin(np.abs(fractional_delay - phase_grid)))
        if phase_index in {0, num_phases}:
            integer_delay += int(phase_index == num_phases)
            path_indices = np.asarray([integer_delay + filter_delay], dtype=int)
            path_weights = np.asarray([1.0], dtype=np.float64)
        else:
            path_indices = integer_delay + np.arange(filter_length, dtype=int)
            path_weights = polyphase_matrix[phase_index, :].copy()
        indices.append(path_indices)
        weights.append(path_weights)
        max_index = max(max_index, int(path_indices[-1]))
    return indices, weights, max_index + 1


def _build_lagrange_delay_filters(delay_samples, interpolation_order):
    indices = []
    weights = []
    max_index = 0
    for delay in np.asarray(delay_samples, dtype=np.float64).reshape(-1):
        nearest_integer = int(_matlab_round(delay))
        if abs(delay - nearest_integer) < 32.0 * np.spacing(max(1.0, abs(delay))):
            path_indices = np.asarray([nearest_integer], dtype=int)
            path_weights = np.asarray([1.0], dtype=np.float64)
        else:
            first_index = max(0, math.floor(delay) - interpolation_order // 2)
            path_indices = first_index + np.arange(interpolation_order + 1)
            path_weights = np.ones(interpolation_order + 1, dtype=np.float64)
            for coefficient_index in range(path_indices.size):
                other = np.delete(np.arange(path_indices.size), coefficient_index)
                path_weights[coefficient_index] = np.prod(
                    (delay - path_indices[other])
                    / (path_indices[coefficient_index] - path_indices[other])
                )
            path_weights /= np.linalg.norm(path_weights)
        indices.append(path_indices.astype(int))
        weights.append(path_weights)
        max_index = max(max_index, int(np.max(path_indices)))
    return indices, weights, max_index + 1


def _normalize_spherical_angles(azimuth, zenith):
    zenith = zenith % 360.0
    if zenith > 180.0:
        zenith = 360.0 - zenith
        azimuth += 180.0
    azimuth = (azimuth + 180.0) % 360.0 - 180.0
    return azimuth, zenith


def _spherical_unit_vector(azimuth, zenith):
    azimuth_rad = np.deg2rad(azimuth)
    zenith_rad = np.deg2rad(zenith)
    return np.asarray(
        [
            np.sin(zenith_rad) * np.cos(azimuth_rad),
            np.sin(zenith_rad) * np.sin(azimuth_rad),
            np.cos(zenith_rad),
        ],
        dtype=np.float64,
    )


def _calc_field(antenna_pattern, zenith, azimuth, slant_angle):
    if str(antenna_pattern) == "38.901":
        element_gain_db = 8.0 + _calc_element_attenuation(zenith, azimuth)
        amplitude = np.sqrt(10.0 ** (element_gain_db / 10.0))
    elif str(antenna_pattern) == "isotropic":
        amplitude = 1.0
    else:
        raise ValueError(f"Unsupported antenna pattern: {antenna_pattern}.")
    slant_angle_rad = np.deg2rad(slant_angle)
    return amplitude * np.cos(slant_angle_rad), amplitude * np.sin(slant_angle_rad)


def _calc_element_attenuation(zenith, azimuth):
    vertical = -min(12.0 * ((zenith - 90.0) / 65.0) ** 2, 30.0)
    horizontal = -min(12.0 * (azimuth / 65.0) ** 2, 30.0)
    return -min(-(vertical + horizontal), 30.0)


def _get_optional_scalar(input_struct, field_name, default_value) -> float:
    value = np.asarray(getattr(input_struct, field_name, default_value))
    if (
        value.size != 1
        or not np.isrealobj(value)
        or not np.isfinite(value.reshape(-1)[0])
    ):
        raise ValueError(f"{field_name} must be a finite real scalar.")
    return float(value.reshape(-1)[0])


def _draw_uniforms(stream: Any, count: int):
    if stream is None:
        return np.random.rand(int(count))
    return np.asarray(stream.rand(int(count)), dtype=np.float64)


def _validate_required_inputs(Chan, SysPar) -> None:
    required_fields = (
        "DelayProfile",
        "DelaySpread",
        "MaximumDopplerShift",
        "f_samp",
        "T_samp",
        "UE_AntArraySize",
        "UE_AntSpacing",
        "UE_AntPolarizationAngles",
        "UE_AntPattern",
        "gNB_AntArraySize",
        "gNB_AntSpacing",
        "gNB_AntPolarizationAngles",
        "gNB_AntPattern",
        "link_direction",
    )
    for field_name in required_fields:
        if not hasattr(Chan, field_name):
            raise ValueError(f"Chan.{field_name} is required.")
    if not hasattr(SysPar, "SimCtrl") or not hasattr(SysPar.SimCtrl, "N_frame"):
        raise ValueError("SysPar.SimCtrl.N_frame is required.")
    positive_scalars = np.asarray(
        [Chan.DelaySpread, Chan.f_samp, Chan.T_samp, SysPar.SimCtrl.N_frame],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(positive_scalars)) or np.any(positive_scalars <= 0):
        raise ValueError("DelaySpread, f_samp, T_samp, and N_frame must be positive.")
    doppler = np.asarray(Chan.MaximumDopplerShift)
    if doppler.size != 1 or not np.isfinite(doppler.reshape(-1)[0]):
        raise ValueError("MaximumDopplerShift must be a finite scalar.")


def _generate_cdl2_realization(
    *,
    Chan,
    save_path_gains,
    device,
    geometry: _CdlAntennaGeometry,
    clusters: _CdlClusterParameters,
    initialization: _CdlRayInitialization,
    sampling: _CdlSamplingLayout,
    motion: _CdlMotion,
):
    """Pass borrowed realization inputs through the historical numerical boundary."""
    return _generate_cdl2_torch(
        Chan=Chan,
        path_power=clusters.powers,
        path_filters=sampling.path_filters,
        len_fir=sampling.fir_length,
        n_batch_samp=sampling.batch_samples,
        time_seq=sampling.time_seconds,
        ue_ant_locs=geometry.ue_positions,
        ue_ant_polar_angles=geometry.ue_polarization_degrees,
        bs_ant_locs=geometry.bs_positions,
        bs_ant_polar_angles=geometry.bs_polarization_degrees,
        initial_phases=initialization.phase_radians,
        ray_coupling=initialization.ray_coupling,
        velocity_unit_vector=motion.velocity_direction,
        doppler_hz=motion.doppler_hz,
        kappa_inv_sqrt=clusters.inverse_sqrt_cross_polarization_ratio,
        angles_aod=clusters.azimuth_departure_degrees,
        angles_aoa=clusters.azimuth_arrival_degrees,
        angles_zod=clusters.zenith_departure_degrees,
        angles_zoa=clusters.zenith_arrival_degrees,
        c_asd=clusters.azimuth_departure_spread_degrees,
        c_asa=clusters.azimuth_arrival_spread_degrees,
        c_zsd=clusters.zenith_departure_spread_degrees,
        c_zsa=clusters.zenith_arrival_spread_degrees,
        los_path_index=initialization.los_path_index,
        los_initial_phase=initialization.los_phase_radians,
        save_path_gains=save_path_gains,
        device=device,
    )


def _generate_cdl_diffuse_coefficients(
    *,
    path_index,
    bs_pattern,
    ue_pattern,
    bs_slant_angle,
    ue_slant_angle,
    tx_position,
    rx_position,
    clusters: _CdlClusterParameters,
    initialization: _CdlRayInitialization,
    sampling: _CdlSamplingLayout,
    motion: _CdlMotion,
):
    """Pass borrowed realization inputs through the historical numerical boundary."""
    return _generate_diffuse_cluster(
        path_index=path_index,
        ray_coupling=initialization.ray_coupling,
        initial_phases=initialization.phase_radians,
        c_asd=clusters.azimuth_departure_spread_degrees,
        c_asa=clusters.azimuth_arrival_spread_degrees,
        c_zsd=clusters.zenith_departure_spread_degrees,
        c_zsa=clusters.zenith_arrival_spread_degrees,
        kappa_inv_sqrt=clusters.inverse_sqrt_cross_polarization_ratio,
        cluster_aod=clusters.azimuth_departure_degrees[path_index],
        cluster_aoa=clusters.azimuth_arrival_degrees[path_index],
        cluster_zod=clusters.zenith_departure_degrees[path_index],
        cluster_zoa=clusters.zenith_arrival_degrees[path_index],
        bs_pattern=bs_pattern,
        ue_pattern=ue_pattern,
        bs_slant_angle=bs_slant_angle,
        ue_slant_angle=ue_slant_angle,
        tx_position=tx_position,
        rx_position=rx_position,
        velocity_unit_vector=motion.velocity_direction,
        doppler_hz=motion.doppler_hz,
        time_seq=sampling.time_seconds,
    )


def _generate_cdl_los_coefficients(
    *,
    path_index,
    bs_pattern,
    ue_pattern,
    bs_slant_angle,
    ue_slant_angle,
    tx_position,
    rx_position,
    clusters: _CdlClusterParameters,
    initialization: _CdlRayInitialization,
    sampling: _CdlSamplingLayout,
    motion: _CdlMotion,
):
    """Pass borrowed realization inputs through the historical numerical boundary."""
    return _generate_los_path(
        ray_aod=clusters.azimuth_departure_degrees[path_index],
        ray_aoa=clusters.azimuth_arrival_degrees[path_index],
        ray_zod=clusters.zenith_departure_degrees[path_index],
        ray_zoa=clusters.zenith_arrival_degrees[path_index],
        bs_pattern=bs_pattern,
        ue_pattern=ue_pattern,
        bs_slant_angle=bs_slant_angle,
        ue_slant_angle=ue_slant_angle,
        tx_position=tx_position,
        rx_position=rx_position,
        velocity_unit_vector=motion.velocity_direction,
        doppler_hz=motion.doppler_hz,
        time_seq=sampling.time_seconds,
        initial_phase=initialization.los_phase_radians,
    )


def _generate_cdl_los_tensor_coefficients(
    *,
    initial_phase,
    real_dtype,
    complex_dtype,
    device,
    angles: _CdlLosAngles,
    arrays: _CdlPolarizedArrays,
    motion: _CdlMotion,
):
    """Pass borrowed realization inputs through the historical numerical boundary."""
    return _generate_los_path_torch(
        ray_aod=angles.azimuth_departure_degrees,
        ray_aoa=angles.azimuth_arrival_degrees,
        ray_zod=angles.zenith_departure_degrees,
        ray_zoa=angles.zenith_arrival_degrees,
        bs_pattern=arrays.bs_pattern,
        ue_pattern=arrays.ue_pattern,
        bs_slant=arrays.bs_slant_radians,
        ue_slant=arrays.ue_slant_radians,
        bs_positions=arrays.bs_positions,
        ue_positions=arrays.ue_positions,
        velocity=motion.velocity_direction,
        doppler_hz=motion.doppler_hz,
        initial_phase=initial_phase,
        real_dtype=real_dtype,
        complex_dtype=complex_dtype,
        device=device,
    )


__all__ = ["genCDL2", "genCDL2_torch"]
