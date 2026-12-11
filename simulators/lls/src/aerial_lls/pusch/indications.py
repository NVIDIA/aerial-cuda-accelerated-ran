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

"""Typed PUSCH receiver-to-indication projections."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .config import PuschCaseConfig
from .uci import calculate_uci_segment_lengths, effective_harq_ack_bit_length
from .workflow import PuschCaseResult


def _resolve_uci_detection_statuses(
    config: PuschCaseConfig,
    lengths: tuple[int, int, int],
    confidences: tuple[float, float, float],
    noise_variance: float | None = None,
) -> list[int]:
    """Resolve existing UCI FAPI detection statuses from bit lengths, confidence and forced zero input."""
    g_harq, _g_reserved, g_csi1, g_csi2, _g_sch = calculate_uci_segment_lengths(config)
    encoded_lengths = (g_harq, g_csi1, g_csi2)
    return [
        _uci_detection_status(config, length, confidence, encoded, noise_variance)
        for length, confidence, encoded in zip(
            lengths, confidences, encoded_lengths, strict=True
        )
    ]


def _uci_detection_status(
    config: PuschCaseConfig,
    length: int,
    confidence: float,
    encoded: int,
    noise_variance: float | None,
) -> int:
    """Apply the detection rule for one UCI segment."""
    if not length:
        return 0
    if length > 11:
        return 1 if confidence > 0 else 2
    if not config.receiver.uci_dtx_enabled:
        return 0
    threshold = 0.2
    if length > 2:
        # MATLAB's division by zero yields Inf before the cap.
        threshold = (
            0.8
            if encoded == 0
            else min(
                0.8,
                max(0.1, threshold * np.sqrt(64 / encoded) * np.sqrt(length / 4)),
            )
        )
    noise_floor = (
        noise_variance is not None
        and noise_variance < config.receiver.covariance_regularizer + 1e-10
    )
    dtx = (
        config.force_receive_zero
        or noise_floor
        or confidence < threshold * config.receiver.uci_dtx_threshold
    )
    return 3 if dtx else 4


def receiver_uci_output(
    config: PuschCaseConfig, result: PuschCaseResult
) -> dict[str, object]:
    """Resolve payload, CRC, DTX, and detection semantics for FAPI."""

    config = replace(
        config,
        csi_part2_bit_length=result.receiver.effective_csi_part2_bit_length,
    )
    trace = result.receiver.trace
    lengths = (
        effective_harq_ack_bit_length(config),
        config.csi_part1_bit_length,
        config.csi_part2_bit_length,
    )
    payloads = tuple(
        trace[name].detach().cpu().numpy()
        if length and name in trace
        else np.zeros(0, dtype="u1")
        for length, name in zip(
            lengths,
            ("decoded_harq_payload", "decoded_csi1_payload", "decoded_csi2_payload"),
            strict=True,
        )
    )
    confidences = tuple(
        float(trace[name].detach().cpu()) if length and name in trace else 0.0
        for length, name in zip(
            lengths,
            ("harq_confidence", "csi1_confidence", "csi2_confidence"),
            strict=True,
        )
    )
    noise = trace.get("noise_variance")
    noise_variance = float(noise.mean().detach().cpu()) if noise is not None else None
    statuses = _resolve_uci_detection_statuses(
        config, lengths, confidences, noise_variance
    )
    crc_flags = np.asarray(
        [
            int(status == 2)
            for length, status in zip(lengths, statuses, strict=True)
            if length > 11
        ],
        dtype="u1",
    )
    if crc_flags.size == 0:
        crc_flags = np.zeros(1, dtype="u1")
    return {
        "lengths": lengths,
        "payloads": payloads,
        "statuses": tuple(statuses),
        "dtxs": np.asarray(
            [int(status == 3) for status in statuses],
            dtype="u1",
        ),
        "crc_flags": crc_flags,
    }


def receiver_measurements(
    config: PuschCaseConfig, result: PuschCaseResult
) -> dict[str, np.ndarray]:
    """Project accepted receiver measurements onto the FAPI ABI."""

    rx = result.receiver
    grid = rx.receive_grid.detach().cpu().numpy().astype(np.complex128)
    estimate = rx.trace["channel_estimate"].detach().cpu().numpy()
    if estimate.ndim == 3:
        estimate = estimate[..., None]
    noise = rx.equalizer.noise_variance.detach().cpu().numpy().astype(np.float64)
    ree = rx.equalizer.residual_error.detach().cpu().numpy()
    first = 12 * (config.allocation.start_prb_one_based - 1)
    allocated = slice(first, first + 12 * config.allocation.rb_size)
    detector_streams = grid.shape[-1]
    rsrp_linear = np.sum(np.abs(estimate[:, :, allocated, :]) ** 2, axis=(0, 1, 2)) / (
        config.allocation.rb_size * 12 * detector_streams
    )
    early_estimate = rx.trace.get("channel_early_estimate")
    if early_estimate is None:
        early_rsrp_linear = rsrp_linear[0]
    else:
        early = early_estimate.detach().cpu().numpy()
        early_rsrp_linear = np.sum(np.abs(early[:, :, allocated]) ** 2) / (
            config.allocation.rb_size * 12 * detector_streams
        )
    early_rsrp = 10 * np.log10(early_rsrp_linear)
    if config.receiver.subslot_processing_option == 0:
        rsrp_linear = np.repeat(np.mean(rsrp_linear), rsrp_linear.size)
    else:
        rsrp_linear = np.cumsum(rsrp_linear) / np.arange(1, rsrp_linear.size + 1)
    rsrp = 10 * np.log10(rsrp_linear)
    noise_db = 10 * np.log10(np.mean(noise, axis=1)) + 0.5
    sinr = rsrp - noise_db
    early_noise_tensor = rx.trace.get(
        "early_noise_variance", rx.equalizer.noise_variance_per_dmrs
    )
    early_noise = float(early_noise_tensor.reshape(-1)[0].detach().cpu())
    early_sinr = early_rsrp - (10 * np.log10(early_noise) + 0.5)
    ree_positions = ree if ree.ndim == 3 else ree[..., None]
    post_noise = np.asarray(
        [
            -10 * np.log10(np.real(np.mean(1 / ree_positions[:, allocated, position])))
            for position in range(ree_positions.shape[-1])
        ]
    )
    expected_positions = artifact_dmrs_positions(config)
    if post_noise.size < expected_positions:
        post_noise = np.pad(
            post_noise, (0, expected_positions - post_noise.size), mode="edge"
        )
    powers = np.stack(
        [
            np.sum(
                np.abs(grid[allocated, symbol - 1 : symbol, :]) ** 2, axis=0
            ).reshape(-1)
            for symbol in config.dmrs.symbols
        ],
        axis=1,
    )
    rssi_full = 10 * np.log10(powers)
    rssi = 10 * np.log10(np.sum(powers, axis=0).mean(axis=0))
    early_powers = powers[:, : config.dmrs.max_length]
    rssi_ehq = 10 * np.log10(np.sum(early_powers) / config.dmrs.max_length)
    # MATLAB quantizes double measurements before serializing single PDU fields.
    # Retain the historical AWGN projection for established artifact boundaries.
    measurement_dtype = (
        np.float64
        if getattr(config.channel, "channel_type", None) == "P2P"
        else np.float32
    )
    return {
        "rsrp": np.asarray(rsrp, dtype=measurement_dtype).reshape(-1, 1),
        "rsrp_ehq": np.asarray([[early_rsrp]], dtype=measurement_dtype),
        "noise": np.asarray(noise_db, dtype=measurement_dtype).reshape(1, -1),
        "sinr": np.asarray(sinr, dtype=measurement_dtype).reshape(-1, 1),
        "sinr_ehq": np.asarray([[early_sinr]], dtype=measurement_dtype),
        "post_noise": np.asarray(post_noise, dtype=measurement_dtype).reshape(-1, 1),
        "post_sinr": np.asarray(-post_noise, dtype=measurement_dtype).reshape(-1, 1),
        "rssi": np.asarray([[rssi]], dtype=measurement_dtype),
        "rssi_ehq": np.asarray([[rssi_ehq]], dtype=measurement_dtype),
        "rssi_full": np.asarray(rssi_full, dtype=measurement_dtype),
    }


def artifact_dmrs_positions(config: PuschCaseConfig) -> int:
    """Return the DMRS occasion depth exposed by the receiver artifact.

    LLS sizes these diagnostic arrays from the materialized DMRS symbol set.
    The signalled additional-position fields are insufficient for shortened or
    invalid-allocation regression cases, where fewer occasions survive.
    """

    return max(
        1,
        (len(config.dmrs.symbols) + config.dmrs.max_length - 1)
        // config.dmrs.max_length,
    )


__all__ = ["artifact_dmrs_positions", "receiver_measurements", "receiver_uci_output"]
