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

"""GPU-native cuPHY-style PRACH detector."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from aerial_lls.prach.tables import PrachDerivedConfig, PrachTables

from .config import PrachCarrierConfig, PrachOccasionConfig
from .sequence import find_zc_parameters, generate_zc_preamble


@dataclass(frozen=True, slots=True)
class PrachDetectorParameters:
    references: torch.Tensor
    root_indices: tuple[int, ...]
    cyclic_shifts: tuple[int, ...]
    root_starts: tuple[int, ...]
    root_counts: tuple[int, ...]
    threshold: float
    nfft: int
    noncoherent_accumulations: int


@dataclass(frozen=True, slots=True)
class PrachDetection:
    detected_indices: torch.Tensor
    peak_values: torch.Tensor
    delay_samples: torch.Tensor
    delay_seconds: torch.Tensor
    snr_db: torch.Tensor
    rssi_linear: torch.Tensor
    rssi_db: torch.Tensor
    antenna_rssi_db: torch.Tensor
    noise_db: torch.Tensor
    zone_power: torch.Tensor
    zone_maximum: torch.Tensor
    zone_locations: torch.Tensor

    @property
    def detection_count(self) -> int:
        return int(self.detected_indices.numel())


def _prach_threshold_for_antenna_count(
    antennas: int, up_to_two: float, up_to_five: float, above_five: float
) -> float:
    """Select the configured threshold band for a receive antenna count."""
    return up_to_two if antennas <= 2 else up_to_five if antennas <= 5 else above_five


def _prach_detector_threshold(
    carrier: PrachCarrierConfig,
    derived: PrachDerivedConfig,
    occasion: PrachOccasionConfig,
) -> float:
    """Resolve the existing PRACH threshold table and explicit override."""
    antennas = carrier.gnb_antennas
    if carrier.numerology == 1 and derived.l_ra == 839:
        threshold = _prach_threshold_for_antenna_count(
            antennas=antennas, up_to_two=10.0, up_to_five=8.5, above_five=6.0
        )
    elif carrier.numerology == 1 and derived.l_ra == 139:
        threshold = _prach_threshold_for_antenna_count(
            antennas=antennas, up_to_two=12.0, up_to_five=9.5, above_five=7.5
        )
    elif carrier.numerology == 0 and derived.l_ra == 839:
        threshold = _prach_threshold_for_antenna_count(
            antennas=antennas, up_to_two=10.0, up_to_five=8.0, above_five=6.0
        )
    elif carrier.numerology == 0 and derived.l_ra == 139:
        threshold = _prach_threshold_for_antenna_count(
            antennas=antennas, up_to_two=11.0, up_to_five=8.5, above_five=7.0
        )
    else:
        raise ValueError("PRACH detector threshold is undefined")
    if occasion.force_threshold > 0:
        threshold = occasion.force_threshold
    return threshold


def prepare_detector(
    occasion: PrachOccasionConfig,
    derived: PrachDerivedConfig,
    carrier: PrachCarrierConfig,
    tables: PrachTables,
    *,
    device: torch.device | str,
    dtype: torch.dtype = torch.complex64,
) -> PrachDetectorParameters:
    roots = tables.roots_839 if derived.l_ra == 839 else tables.roots_139
    root_indices: list[int] = []
    shifts: list[int] = []
    unique_roots: list[int] = []
    references: list[torch.Tensor] = []
    root_starts: list[int] = []
    root_counts: list[int] = []
    for preamble in range(64):
        root, shift = find_zc_parameters(
            preamble_index=preamble,
            root_sequence_index=occasion.root_sequence_index,
            length=derived.l_ra,
            restricted_set=occasion.restricted_set,
            n_cs=derived.n_cs,
            logical_roots=roots,
        )
        root_indices.append(root)
        shifts.append(shift)
        if not unique_roots or root != unique_roots[-1]:
            unique_roots.append(root)
            root_starts.append(preamble)
            # LLS forms detector references in NumPy double precision and
            # casts only the completed sequence to complex64.  Keep the same
            # operation order here; constructing the phase directly in
            # float32 moves a few samples by more than the TV RMS contract.
            references.append(
                generate_zc_preamble(
                    derived.l_ra, 0, root, device=device, dtype=torch.complex128
                ).to(dtype)
            )
    for index, start in enumerate(root_starts):
        stop = root_starts[index + 1] if index + 1 < len(root_starts) else 64
        root_counts.append(stop - start)
    threshold = _prach_detector_threshold(carrier, derived, occasion)
    return PrachDetectorParameters(
        references=torch.stack(references).to(dtype),
        root_indices=tuple(root_indices),
        cyclic_shifts=tuple(shifts),
        root_starts=tuple(root_starts),
        root_counts=tuple(root_counts),
        threshold=threshold,
        nfft=1024 if derived.l_ra == 839 else 256,
        # This preserves LLS detPrach.derive_prach_params, whose cuPHY
        # detector ABI currently pins N_nc to one.
        noncoherent_accumulations=1,
    )


def detect_prach(
    oran_samples: torch.Tensor,
    occasion: PrachOccasionConfig,
    derived: PrachDerivedConfig,
    carrier: PrachCarrierConfig,
    parameters: PrachDetectorParameters,
    *,
    fixed_output: bool = False,
) -> PrachDetection:
    """Detect all 64 configured preambles; antennas share each FFT launch."""

    received = oran_samples.transpose(0, 1).to(torch.complex64)
    n_ant = carrier.gnb_antennas
    received = received[:n_ant]
    magnitude = torch.abs(received)
    antenna_rssi_linear = torch.mean(magnitude * magnitude, dim=1)
    antenna_rssi_db = torch.where(
        antenna_rssi_linear == 0,
        torch.full_like(antenna_rssi_linear, -100),
        10
        * torch.log10(
            torch.clamp_min(antenna_rssi_linear, torch.finfo(torch.float32).tiny)
        ),
    )
    rssi_linear = torch.mean(antenna_rssi_linear)
    rssi_db = torch.where(
        rssi_linear == 0,
        torch.full_like(rssi_linear, -100),
        10 * torch.log10(rssi_linear),
    )
    nfft = parameters.nfft
    zone_gap = nfft // derived.l_ra
    zone_power_mean = torch.zeros(64, dtype=torch.float32, device=received.device)
    zone_max_mean = torch.zeros_like(zone_power_mean)
    max_location_mean = torch.zeros_like(zone_power_mean)
    per_repetition = received.shape[1] // derived.n_rep

    for root_position, (start_preamble, zone_count) in enumerate(
        zip(parameters.root_starts, parameters.root_counts, strict=True)
    ):
        averages = torch.zeros(
            (n_ant, derived.l_ra), dtype=torch.complex64, device=received.device
        )
        for repetition in range(derived.n_rep):
            start = per_repetition * repetition + derived.k_bar
            averages += received[:, start : start + derived.l_ra]
        averages = averages / float(derived.n_rep)
        product = averages * torch.conj(parameters.references[root_position])[None, :]
        time_domain = torch.fft.ifft(product, n=nfft, dim=1) * (nfft / derived.l_ra)
        pdp = torch.abs(time_domain).square()
        pdp = torch.cat((pdp[:, -zone_gap:], pdp[:, :-zone_gap]), dim=1)
        for zone in range(zone_count):
            preamble = start_preamble + zone
            start = int(
                (
                    nfft
                    - math.ceil(
                        parameters.cyclic_shifts[preamble] * nfft / derived.l_ra
                    )
                )
                % nfft
            )
            stop = start + int(math.floor(derived.n_cs * nfft / derived.l_ra)) + 1
            values = pdp[:, start:stop]
            powers = torch.mean(values, dim=1)
            maxima, locations = torch.max(values, dim=1)
            zone_power_mean[preamble] = torch.mean(powers)
            zone_max_mean[preamble] = torch.mean(maxima)
            strongest = torch.argmax(maxima)
            max_location_mean[preamble] = (
                locations.gather(0, strongest.reshape(1))[0] - zone_gap
            )

    first_noise = torch.mean(zone_power_mean)
    noise_mask = zone_max_mean < parameters.threshold * first_noise
    if fixed_output:
        selected_count = noise_mask.to(zone_power_mean.dtype).sum()
        second_noise = (zone_power_mean * noise_mask).sum() / selected_count
    else:
        second_noise = (
            torch.mean(zone_power_mean[noise_mask])
            if torch.any(noise_mask)
            else torch.full_like(first_noise, torch.nan)
        )
    noise_db = torch.where(
        (second_noise == 0) | (first_noise == 0),
        torch.full_like(second_noise, -100),
        10 * torch.log10(second_noise),
    )
    threshold = torch.maximum(
        second_noise * parameters.threshold,
        torch.minimum(rssi_linear, torch.ones_like(rssi_linear)) * 1e-2,
    )
    detected_mask = zone_max_mean > threshold
    if fixed_output:
        all_indices = torch.arange(64, dtype=torch.int64, device=received.device)
        detected = torch.where(
            detected_mask, all_indices, -torch.ones_like(all_indices)
        )
        delays = torch.clamp_min(max_location_mean, 0)
        peaks = zone_max_mean
        delay_seconds = delays.to(torch.float64) / (nfft * derived.delta_f_ra_hz)
        snr = 10 * torch.log10(peaks / second_noise) - 10 * math.log10(derived.l_ra)
    else:
        detected = torch.nonzero(detected_mask, as_tuple=False).reshape(-1)
        delays = torch.clamp_min(max_location_mean[detected], 0)
        peaks = zone_max_mean[detected]
        delay_seconds = delays.to(torch.float64) / (nfft * derived.delta_f_ra_hz)
        snr = (
            10 * torch.log10(peaks / second_noise) - 10 * math.log10(derived.l_ra)
            if detected.numel()
            else torch.full((1,), 100.0, dtype=torch.float32, device=received.device)
        )
    return PrachDetection(
        detected_indices=detected,
        peak_values=peaks,
        delay_samples=delays,
        delay_seconds=delay_seconds,
        snr_db=snr,
        rssi_linear=rssi_linear,
        rssi_db=rssi_db,
        antenna_rssi_db=antenna_rssi_db,
        noise_db=noise_db,
        zone_power=zone_power_mean,
        zone_maximum=zone_max_mean,
        zone_locations=max_location_mean,
    )


def compact_prach_detection(value: PrachDetection) -> PrachDetection:
    """Materialize variable-length report fields after fixed graph replay."""

    mask = value.detected_indices >= 0
    return PrachDetection(
        detected_indices=value.detected_indices[mask],
        peak_values=value.peak_values[mask],
        delay_samples=value.delay_samples[mask],
        delay_seconds=value.delay_seconds[mask],
        snr_db=value.snr_db[mask],
        rssi_linear=value.rssi_linear,
        rssi_db=value.rssi_db,
        antenna_rssi_db=value.antenna_rssi_db,
        noise_db=value.noise_db,
        zone_power=value.zone_power,
        zone_maximum=value.zone_maximum,
        zone_locations=value.zone_locations,
    )


__all__ = [
    "PrachDetection",
    "PrachDetectorParameters",
    "detect_prach",
    "prepare_detector",
    "compact_prach_detection",
]
