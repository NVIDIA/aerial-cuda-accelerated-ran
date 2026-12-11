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

"""PUSCH gNB cuPHY artifact serialization."""

from __future__ import annotations

from dataclasses import replace
from enum import Enum
from pathlib import Path

import h5py
import numpy as np
import torch as torch
from numpy.typing import NDArray

from aerial_lls.artifacts.serialization.hdf5_write_nv import (
    create_h5_file,
    prepare_artifact_path,
)
from aerial_lls.fronthaul.compression import fp16nv
from aerial_lls.pusch.artifact_projection import project_pusch_receiver_artifacts
from aerial_lls.pusch.config import PuschCaseConfig
from aerial_lls.pusch.equalizer import PuschEqualizerResult as _PuschEqualizerResult
from aerial_lls.pusch.receiver import PuschRxResult as _PuschRxResult
from aerial_lls.pusch.uci import calculate_uci_segment_lengths
from aerial_lls.pusch.workflow import PuschCaseResult

from .pusch_host import (
    ArtifactCache as _ArtifactCache,
)
from .pusch_host import (
    host_snapshot as _host_snapshot,
)
from .pusch_schema import (
    _artifact_dmrs_positions as _artifact_dmrs_positions,
)
from .pusch_schema import (
    _artifact_prg_size,
    _compound,
    _low_papr_parameters,
    _lsb_bitmask,
    _packed_bits,
    _packed_uci_bits,
    _padded_fapi_v3_csi2_fields,
    _receiver_uci_output,
    _reverse_axes,
    _rx_measurements,
    _static_chest_tables,
    _structured_complex,
    _structured_complex_fp16,
    _structured_complex_fp64,
    _write_carrier_channel_parameters,
    _write_rkhs_tables,
)


class _PuschDiagnosticLayout(Enum):
    NORMAL = "normal"
    COMPACT = "compact"
    HARQ = "harq"


def _pusch_diagnostic_layout(config, estimate_shape):
    """Select the shared channel/CFO layout before emitting any datasets."""
    if config.artifact_profile.pusch_compact_harq_estimate_layout:
        return _PuschDiagnosticLayout.HARQ
    if (
        config.dmrs.additional_position == 0
        or len(estimate_shape) == 3
        or estimate_shape[-1] == 1
    ):
        return _PuschDiagnosticLayout.COMPACT
    return _PuschDiagnosticLayout.NORMAL


def _write_pusch_channel_estimate_diagnostics(
    artifact: h5py.File,
    config: PuschCaseConfig,
    rx: _PuschRxResult,
    allocated: slice,
    covariance: NDArray[np.generic],
    layout: _PuschDiagnosticLayout,
) -> None:
    """Write LS/channel/covariance diagnostics using the selected layout."""
    estimate = rx.channel_estimate
    estimate_trace = rx.trace["channel_estimate"].detach().cpu().numpy()
    ls_trace = rx.trace["channel_ls_estimate"].detach().cpu().numpy()
    if estimate_trace.ndim == 3:
        estimate_trace = estimate_trace[..., None]
    if ls_trace.ndim == 3:
        ls_trace = ls_trace[..., None]
    if layout is not _PuschDiagnosticLayout.NORMAL:
        ls_data = (
            ls_trace[allocated.start : allocated.stop : 2]
            .squeeze(-1)
            .transpose(2, 1, 0)
        )
        if ls_data.shape[0] == 1:
            ls_data = ls_data.squeeze(0)
    else:
        ls_data = ls_trace[allocated.start : allocated.stop : 2].transpose(3, 2, 1, 0)
    if config.receiver.channel_estimator == 1 and config.artifact_chest_debug_enabled:
        artifact.create_dataset(
            "reference_ChEst_w_delay_est_H_LS_est_save0",
            data=_structured_complex(ls_data),
        )
        artifact.create_dataset(
            "reference_ChEst_w_delay_est_R10",
            data=_structured_complex(
                rx.trace["channel_r1"].detach().cpu().numpy().reshape(1, -1)
            ),
        )
        artifact.create_dataset(
            "reference_ChEst_w_delay_est_delay_mean0",
            data=rx.trace["channel_delay_mean"]
            .detach()
            .cpu()
            .numpy()
            .astype("<f4")
            .reshape(1, -1),
        )
        for name, value in (
            ("shiftSeq0", estimate.shift_sequence),
            ("shiftSeq40", estimate.shift_sequence4),
            ("unShiftSeq0", estimate.unshift_sequence),
            ("unShiftSeq40", estimate.unshift_sequence4),
        ):
            artifact.create_dataset(
                f"reference_ChEst_w_delay_est_{name}",
                data=_structured_complex(value.detach().cpu().numpy().reshape(1, -1)),
            )
    if layout is not _PuschDiagnosticLayout.NORMAL:
        h_est = estimate_trace[:, :, allocated, :].squeeze(-1).transpose(2, 1, 0)
    else:
        h_est = estimate_trace[:, :, allocated, :].transpose(3, 2, 1, 0)
    artifact.create_dataset("reference_H_est0", data=_structured_complex(h_est))
    if layout is not _PuschDiagnosticLayout.NORMAL:
        n_cov = covariance.squeeze(-1)
        n_cov = (
            n_cov.squeeze(-1).T if n_cov.shape[-1] == 1 else n_cov.transpose(2, 1, 0)
        )
    else:
        n_cov = covariance.transpose(3, 2, 1, 0)
    artifact.create_dataset(
        "reference_nCov0",
        data=(
            n_cov.real.astype("<f4")
            if (
                config.force_receive_zero
                or not np.iscomplexobj(n_cov)
                or not np.any(np.imag(n_cov))
            )
            else _structured_complex(n_cov)
        ),
    )


def _write_pusch_cfo_timing_diagnostics(
    artifact: h5py.File,
    config: PuschCaseConfig,
    equalizer: _PuschEqualizerResult,
    layout: _PuschDiagnosticLayout,
) -> None:
    """Write CFO, timing and frequency-compensation diagnostics in source order."""
    cfo_angle = equalizer.cfo_angle[:, :1].detach().cpu().numpy().astype("<f4").T
    cfo_hz = equalizer.cfo_hz[:, :1].detach().cpu().numpy().astype("<f4").T
    timing = equalizer.timing_offset[:, :1].detach().cpu().numpy().astype("<f4").T
    timing_us = (
        equalizer.timing_microseconds[:, :1].detach().cpu().numpy().astype("<f4").T
    )
    timing_main = timing if config.receiver.timing_estimation_enabled else timing[:, :1]
    timing_us_main = (
        timing_us if config.receiver.timing_estimation_enabled else timing_us[:, :1]
    )
    for name in ("reference_cfoAngle", "reference_cfoAngle0"):
        artifact.create_dataset(name, data=cfo_angle)
    artifact.create_dataset("reference_cfoEstHz0", data=cfo_hz)
    artifact.create_dataset("reference_cfoEstHzPerUe", data=cfo_hz.T)
    artifact.create_dataset("reference_taEst0", data=timing_main)
    artifact.create_dataset("reference_taEstMicroSec0", data=timing_us_main)
    artifact.create_dataset("reference_taEstSec0", data=timing_us_main * 1e-6)
    artifact.create_dataset(
        "reference_taEstMicroSecPerUe",
        data=timing_us.T,
    )
    cfo_rotation = (
        equalizer.cfo_rotation[:, :, 0].detach().cpu().numpy().astype(np.complex64).T
    )
    artifact.create_dataset(
        "reference_cfoEst",
        data=(
            np.ones((1, 14), dtype="<f4")
            if (
                layout is not _PuschDiagnosticLayout.NORMAL
                or not config.receiver.cfo_estimation_enabled
            )
            else _structured_complex(cfo_rotation)
        ),
    )
    artifact.create_dataset("reference_cfoEst0", data=_structured_complex(cfo_rotation))
    artifact.create_dataset(
        "reference_foCompensationBuffer0",
        data=(
            _structured_complex_fp64(
                np.asarray([[config.fo_compensation_buffer]], dtype="<c16")
            )
            if config.receiver.weighted_average_cfo_enabled
            and config.fo_compensation_buffer.imag
            else np.asarray([[config.fo_compensation_buffer.real]], dtype="<f8")
            if config.receiver.weighted_average_cfo_enabled
            else np.ones((1, 1), dtype="<f8")
        ),
    )
    fo_buffer_output = (
        equalizer.fo_compensation_buffer_output.detach().cpu().numpy().reshape(1, 1)
    )
    artifact.create_dataset(
        "reference_foCompensationBufferOutput0",
        data=(
            _structured_complex_fp64(fo_buffer_output)
            if config.receiver.weighted_average_cfo_enabled
            else np.ones((1, 1), dtype="<f8")
        ),
    )


def _write_pusch_uci_diagnostics(
    artifact: h5py.File,
    config: PuschCaseConfig,
    rx: _PuschRxResult,
    uci_output: dict[str, object],
    uci_statuses: tuple[int, int, int],
    g_harq: int,
) -> None:
    """Write UCI statuses, LLRs, CRC/DTX flags and decoded payloads."""
    artifact.create_dataset(
        "reference_uciCsi1DetStatus",
        data=np.asarray([[uci_statuses[1]]], dtype="u1"),
    )
    artifact.create_dataset(
        "reference_uciCsi2DetStatus",
        data=np.asarray([[uci_statuses[2]]], dtype="u1"),
    )
    artifact.create_dataset(
        "reference_uciHarqDetStatus",
        data=np.asarray(
            [[uci_statuses[0]]],
            dtype="u1",
        ),
    )
    # UCI detection status, LLR workspaces, CRC/DTX flags, and payloads.
    decoded_payloads = uci_output["payloads"]
    assert isinstance(decoded_payloads, tuple)
    decoded_harq, decoded_csi1, decoded_csi2 = decoded_payloads
    if g_harq:
        harq_llrs = rx.trace["harq_llrs"].detach().cpu().numpy()
        artifact.create_dataset(
            "reference_firstHarqUciCb",
            data=np.zeros((1, 1), dtype="<u4"),
        )
        artifact.create_dataset(
            "reference_harqLLRs0",
            data=fp16nv(harq_llrs, config.channel.fp16_algorithm)
            .astype("<f2")
            .reshape(1, -1),
        )
    if config.csi_part1_bit_length:
        artifact.create_dataset(
            "reference_csi1LLRs0",
            data=fp16nv(
                rx.trace["csi1_llrs"].detach().cpu().numpy(),
                config.channel.fp16_algorithm,
            )
            .astype("<f2")
            .reshape(1, -1),
        )
    if config.csi_part2_bit_length:
        artifact.create_dataset(
            "reference_csi2LLRs0",
            data=fp16nv(
                rx.trace["csi2_llrs"].detach().cpu().numpy(),
                config.channel.fp16_algorithm,
            )
            .astype("<f2")
            .reshape(1, -1),
        )
    if (
        config.harq_ack_bit_length
        or config.csi_part1_bit_length
        or config.csi_part2_bit_length
    ):
        sch_llrs = rx.trace["descrambled_llrs"].detach().cpu().numpy()
        artifact.create_dataset(
            "reference_schLLRs0",
            data=fp16nv(sch_llrs, config.channel.fp16_algorithm)
            .astype("<f2")
            .reshape(1, -1),
        )
        artifact.create_dataset(
            "reference_uciCrcFlags",
            data=np.asarray(uci_output["crc_flags"], dtype="u1").reshape(1, -1),
        )
        artifact.create_dataset(
            "reference_uciDTXs",
            data=np.asarray(uci_output["dtxs"], dtype="u1").reshape(1, 3),
        )
        payload_parts: list[NDArray[np.generic]] = []
        if config.harq_ack_bit_length:
            payload_parts.append(_packed_uci_bits(decoded_harq))
        if config.csi_part1_bit_length:
            payload_parts.append(_packed_uci_bits(decoded_csi1))
        if config.csi_part2_bit_length:
            payload_parts.append(_packed_uci_bits(decoded_csi2))
        artifact.create_dataset(
            "reference_uciPayloads",
            data=np.concatenate(payload_parts).reshape(1, -1),
        )


def _write_pusch_rate_recovery_diagnostics(
    artifact: h5py.File,
    config: PuschCaseConfig,
    rx: _PuschRxResult,
    data_present: bool,
) -> None:
    """Write decoder LLR/index workspaces for the selected data-presence policy."""
    if data_present:
        # MATLAB exports decoder-facing derateCbs, while its persistent
        # HARQ llrBuffer retains the unclipped accumulated values.
        derated = rx.trace["decoder_llrs"].detach().cpu().numpy()
        expanded = np.vstack(
            (
                np.zeros((2 * config.coding.lifting_size, derated.shape[1])),
                derated,
            )
        ).astype(np.float32)
        indices = rx.trace["derate_indices"].detach().cpu().numpy()
        sizes = rx.trace["derate_sizes"].detach().cpu().numpy().reshape(-1)
        packed_indices = np.concatenate(
            [indices[: int(size), block] for block, size in enumerate(sizes)]
        )
        _unused_derate_h5 = expanded.reshape(1, -1, order="F")
        rm_h5 = expanded.astype(np.float16).astype(np.float32).reshape(1, -1, order="F")
        indices_h5 = packed_indices.astype("<u4").reshape(1, -1)
        sizes_h5 = sizes.astype("<u4").reshape(1, -1)
    else:
        _unused_derate_h5 = np.zeros((0, 0), dtype="<f4")
        rm_h5 = np.zeros((1, 0), dtype="<f4")
        indices_h5 = np.zeros((0, 0), dtype="<u4")
        sizes_h5 = np.zeros((0, 0), dtype="<u4")
    artifact.create_dataset("reference_rmOutLLRs0", data=rm_h5.astype("<f2"))
    artifact.create_dataset("reference_derateCbsIndices", data=indices_h5)
    artifact.create_dataset("reference_derateCbsIndicesSizes", data=sizes_h5)


def write_pusch_gnb_core(
    destination: Path | str,
    config: PuschCaseConfig,
    result: PuschCaseResult,
    *,
    new_data_indicator: int = 1,
    _artifact_cache: _ArtifactCache | None = None,
    _include_slot_shared: bool = True,
    compression_widths: tuple[int, ...] = (14, 9),
    early_harq_enabled: bool = True,
) -> Path:
    """Write the complete LLS TC7201 gNB cuPHY artifact."""

    path = prepare_artifact_path(destination)
    rx = result.receiver
    config = replace(
        config,
        csi_part2_bit_length=rx.effective_csi_part2_bit_length,
    )
    artifact_grid = (
        result.physical_receive_grid
        if result.physical_receive_grid is not None
        else rx.receive_grid
    )
    artifact_grid_host = _host_snapshot(artifact_grid, _artifact_cache)
    receive = artifact_grid_host.transpose(2, 1, 0)
    if receive.shape[0] == 1:
        receive = receive.squeeze(0)
    _unused_payload = result.payload.detach().cpu().numpy()
    decoded = rx.trace["decoded_code_blocks"].detach().cpu().numpy().T
    iterations = rx.trace["ldpc_iterations"].detach().cpu().numpy().astype(np.float64)
    first = 12 * (config.allocation.start_prb_one_based - 1)
    allocated = slice(first, first + 12 * config.allocation.rb_size)
    equalized_grid = rx.equalizer.symbols.detach().cpu().numpy()
    equalized = equalized_grid[allocated].transpose(2, 1, 0)
    if config.allocation.layers == 1:
        equalized = equalized.squeeze(0)
    _unused_descrambled = (
        rx.trace["descrambled_llrs"].detach().cpu().numpy().reshape(1, -1)
    )
    equalizer = rx.equalizer
    covariance = equalizer.covariance.detach().cpu().numpy().copy()
    weights = equalizer.weights.detach().cpu().numpy()
    _unused_ree = equalizer.residual_error.detach().cpu().numpy()
    ree_tv_source = (
        equalizer.residual_error_tv
        if equalizer.residual_error_tv is not None
        else equalizer.residual_error
    )
    ree_tv = ree_tv_source.detach().cpu().numpy()
    demapper = rx.soft_demapper.grid.detach().cpu().numpy()
    # detPusch serializes/compresses the post-fronthaul physical grid.  FAPI,
    # by contrast, compresses the uncompensated channel grid below.
    # detPusch stores these references as single; FAPI independently quantizes
    # the original double measurements before converting its PDU fields.
    measurements = {
        name: values.astype(np.float32, copy=False)
        for name, values in _rx_measurements(config, result).items()
    }
    if not early_harq_enabled:
        measurements = dict(measurements)
        measurements["rsrp_ehq"] = np.zeros_like(measurements["rsrp_ehq"])
        measurements["sinr_ehq"] = np.zeros_like(measurements["sinr_ehq"])
    g_harq, g_harq_reserved, g_csi1, g_csi2, g_ulsch = calculate_uci_segment_lengths(
        config
    )
    uci_output = _receiver_uci_output(config, result)
    uci_statuses = uci_output["statuses"]
    assert isinstance(uci_statuses, tuple)
    low_papr_group, low_papr_sequence = _low_papr_parameters(
        config, device=result.transmit.resource_grid.device
    )
    receiver_projection = project_pusch_receiver_artifacts(config, result)
    layout = _pusch_diagnostic_layout(config, rx.trace["channel_estimate"].shape)
    data_present = bool(int(config.pdu_bitmap) & 1)
    with create_h5_file(path) as artifact:
        # Slot-level inputs and optional transmitted/carrier references
        # (saveTV_pusch_cuphy in detPusch.m).
        artifact.attrs["lls_scope"] = f"tc{config.case_id}_complete"
        artifact.attrs["full_lls_schema_complete"] = np.uint8(1)
        if _include_slot_shared:
            artifact.create_dataset("DataRx", data=_structured_complex_fp16(receive))
        if config.artifact_profile.pusch_include_transmitted_grid:
            transmitted = result.transmit.resource_grid.detach().cpu().numpy()
            artifact.create_dataset(
                "X_tf_transmitted_from_UE_0",
                data=_structured_complex_fp64(_reverse_axes(transmitted)),
            )
            _write_carrier_channel_parameters(artifact, config)
        if config.receiver.channel_estimator == 2:
            _write_rkhs_tables(artifact, config.channel.fp16_algorithm)
        x72_h5 = receiver_projection.x72_input_h5
        artifact.create_dataset(
            "X_ULPIA_input_fp16", data=_structured_complex_fp16(x72_h5)
        )
        # Equalizer input, channel estimates, covariance, and coefficients.
        artifact.create_dataset("reference_X_est0", data=_structured_complex(equalized))
        _write_pusch_channel_estimate_diagnostics(
            artifact, config, rx, allocated, covariance, layout
        )
        if weights.ndim == 3:
            weights = weights[None]
        artifact.create_dataset(
            "reference_Eq_coef0",
            data=_structured_complex(weights[:, :, :, allocated].transpose(3, 2, 1, 0)),
        )
        ree_output = (
            (
                ree_tv[:, allocated, :].squeeze(-1).T
                if layout is not _PuschDiagnosticLayout.NORMAL
                else ree_tv[:, allocated, :].transpose(2, 1, 0)
            )
            if ree_tv.ndim == 3
            else ree_tv[:, allocated].T
        )
        artifact.create_dataset(
            "reference_Ree0",
            data=(
                _structured_complex(ree_output.astype("<c8"))
                if (
                    layout is _PuschDiagnosticLayout.HARQ
                    or (
                        np.iscomplexobj(ree_output) and np.any(np.imag(ree_output) != 0)
                    )
                )
                else np.real(ree_output).astype("<f4")
            ),
        )
        # Demapper, descrambler, rate-recovery, and LDPC references.
        padded_demapper = np.zeros((8, *demapper.shape[1:]), dtype=demapper.dtype)
        padded_demapper[: demapper.shape[0]] = demapper
        artifact.create_dataset(
            "reference_eqOutLLRs0",
            data=fp16nv(padded_demapper, config.channel.fp16_algorithm)
            .astype("<f2")
            .transpose(3, 2, 1, 0),
        )
        _write_pusch_rate_recovery_diagnostics(artifact, config, rx, data_present)
        artifact.create_dataset("reference_TbCbs_est0", data=decoded.astype("u1"))
        artifact.create_dataset("reference_ldpcNumItr", data=iterations)
        artifact.create_dataset(
            "StartPrb",
            data=np.asarray(
                [[config.allocation.bwp_start + config.allocation.rb_start]],
                dtype="<u2",
            ),
        )
        artifact.create_dataset(
            "Data_sym_loc",
            data=np.asarray(config.allocation.data_symbols, dtype="u1").reshape(1, -1),
        )
        artifact.create_dataset("RxxInv", data=np.ones((1, 1), dtype="<f4"))
        # Residual-error inverse, noise covariance, and static chest tables.
        ree_inverse = receiver_projection.ree_inverse_input
        artifact.create_dataset("Ree_inv_ULPIA_input", data=ree_inverse)
        noise_inverse = 1 / float(equalizer.noise_variance.reshape(-1)[-1])
        noise_power = np.repeat(
            (noise_inverse * np.eye(artifact_grid.shape[-1], dtype=np.complex64))[None],
            config.allocation.rb_size,
            axis=0,
        )
        if config.allocation.rb_size == 1:
            noise_power = noise_power[0]
        artifact.create_dataset("Noise_pwr", data=_structured_complex(noise_power))
        wfreq, wfreq4, wfreq_small = _static_chest_tables(config)
        artifact.create_dataset("WFreq", data=wfreq)
        artifact.create_dataset("WFreq4", data=wfreq4)
        artifact.create_dataset("WFreqSmall", data=wfreq_small)
        spacing = 15e3 * 2**config.carrier.numerology
        window = config.receiver.delay_spread_seconds
        static_delay = (window - window / 8) / 2
        static_shift = (
            np.exp(2j * np.pi * static_delay * spacing * np.arange(0, 96, 2))
            .astype(np.complex64)
            .reshape(1, -1)
        )
        static_unshift = (
            np.exp(-2j * np.pi * static_delay * spacing * np.arange(-1, 96))
            .astype(np.complex64)
            .reshape(1, -1)
        )
        artifact.create_dataset("ShiftSeq", data=_structured_complex_fp16(static_shift))
        artifact.create_dataset(
            "ShiftSeq4", data=_structured_complex_fp16(static_shift[:, :24])
        )
        artifact.create_dataset(
            "UnShiftSeq", data=_structured_complex_fp16(static_unshift)
        )
        artifact.create_dataset(
            "UnShiftSeq4", data=_structured_complex_fp16(static_unshift[:, :49])
        )
        artifact.create_dataset(
            "dmrsSymbIdxs",
            data=np.asarray(config.dmrs.symbols, dtype="<f8").reshape(-1, 1),
        )
        # CFO, timing, and weighted-average tracking state.
        # LLS serializes one tracking column per UE, even when the PDU owns
        # multiple layers.  This writer currently emits one UE per artifact.
        _write_pusch_cfo_timing_diagnostics(artifact, config, equalizer, layout)
        # RSSI, RSRP, noise, SINR, and post-equalizer measurements.
        for name in ("reference_rssi", "reference_rssi0"):
            artifact.create_dataset(name, data=measurements["rssi"])
        for name in ("reference_rssi_ehq", "reference_rssi_ehq0"):
            artifact.create_dataset(name, data=measurements["rssi_ehq"])
        artifact.create_dataset("reference_rssiFull", data=measurements["rssi_full"])
        artifact.create_dataset("reference_rssiFull0", data=measurements["rssi_full"])
        artifact.create_dataset("reference_rsrpdB", data=measurements["rsrp"])
        artifact.create_dataset("reference_rsrpdB_ehq", data=measurements["rsrp_ehq"])
        artifact.create_dataset("reference_noiseVardB", data=measurements["noise"])
        artifact.create_dataset(
            "reference_noiseVardBPerUe", data=measurements["noise"].T
        )
        artifact.create_dataset("reference_sinrdB", data=measurements["sinr"])
        artifact.create_dataset("reference_sinrdB_ehq", data=measurements["sinr_ehq"])
        artifact.create_dataset(
            "reference_postEqNoiseVardB", data=measurements["post_noise"][-1:]
        )
        artifact.create_dataset(
            "reference_postEqNoiseVardBvec", data=measurements["post_noise"]
        )
        artifact.create_dataset(
            "reference_postEqSinrdB", data=measurements["post_sinr"][-1:]
        )
        artifact.create_dataset(
            "reference_postEqSinrdBVec", data=measurements["post_sinr"]
        )
        _write_pusch_uci_diagnostics(
            artifact=artifact,
            config=config,
            rx=rx,
            uci_output=uci_output,
            uci_statuses=uci_statuses,
            g_harq=g_harq,
        )
        # Debug controls and top-level gNB algorithm parameters.
        artifact.create_dataset(
            "debug_pars",
            data=_compound(
                [
                    (
                        "forceNumCsi2BitsFlag",
                        "u1",
                        int(config.forced_csi2_bit_length > 0),
                    ),
                    (
                        "forcedNumCsi2Bits",
                        "<u2",
                        config.forced_csi2_bit_length,
                    ),
                ]
            ),
        )
        csi_sums = config.csi2_maps_sum_of_parameter_sizes
        csi_starts = config.csi2_maps_buffer_start_indices
        csi_buffer = config.csi2_maps_buffer
        artifact.create_dataset(
            "gnb_pars",
            data=_compound(
                [
                    ("nUserGroups", "<f8", 1),
                    ("mu", "<u4", config.carrier.numerology),
                    ("nRx", "<u4", artifact_grid.shape[-1]),
                    ("nPrb", "<u4", config.carrier.grid_resource_blocks),
                    ("cellId", "<u4", config.carrier.cell_identity),
                    ("slotNumber", "<u4", config.carrier.slot_index),
                    ("numTb", "<u4", 1),
                    ("enableEarlyHarq", "u1", int(early_harq_enabled)),
                    (
                        "enableCfoCorrection",
                        "u1",
                        int(config.receiver.cfo_correction_enabled),
                    ),
                    (
                        "enableCfoEstimation",
                        "u1",
                        int(config.receiver.cfo_estimation_enabled),
                    ),
                    (
                        "enableWeightedAverageCfo",
                        "u1",
                        int(config.receiver.weighted_average_cfo_enabled),
                    ),
                    (
                        "enableToEstimation",
                        "u1",
                        int(config.receiver.timing_estimation_enabled),
                    ),
                    (
                        "enableToCorrection",
                        "u1",
                        int(config.receiver.timing_correction_enabled),
                    ),
                    ("TdiMode", "u1", config.receiver.tdi_mode),
                    ("enableDftSOfdm", "u1", int(config.transform_precoding)),
                    (
                        "enableRssiMeasurement",
                        "u1",
                        int(config.receiver.rssi_measurement_enabled),
                    ),
                    ("enableSinrMeasurement", "u1", 1),
                    (
                        "enable_static_dynamic_beamforming",
                        "u1",
                        int(config.static_dynamic_beamforming_enabled),
                    ),
                    (
                        "ldpcEarlyTermination",
                        "<u4",
                        int(config.receiver.ldpc_early_termination_enabled),
                    ),
                    ("ldpcAlgoIndex", "<u4", 0),
                    ("ldpcFlags", "<u4", config.receiver.ldpc_flags),
                    ("ldpcUseHalf", "<u4", 1),
                    ("numBbuLayers", "<u4", config.allocation.layers),
                    ("ldpcMaxNumItr", "u1", config.receiver.ldpc_max_iterations),
                    ("ldpcMaxNumItrAlgIdx", "u1", config.receiver.ldpc_dmi_method),
                    ("dmrsChEstAlgIdx", "u1", config.receiver.channel_estimator),
                    (
                        "enablePerPrgChEst",
                        "u1",
                        int(config.per_prg_channel_estimation_enabled),
                    ),
                    (
                        "eqCoeffAlgoIdx",
                        "u1",
                        (
                            3 + config.receiver.covariance_shrinkage_method
                            if config.receiver.irc_enabled
                            and config.receiver.covariance_shrinkage_enabled
                            else 2
                            if config.receiver.irc_enabled
                            else 1
                        ),
                    ),
                    ("listLength", "u1", config.receiver.uci_list_length),
                    ("enableCsiP2Fapiv3", "u1", int(config.csi2_fapi_v3_enabled)),
                    ("nCsi2Maps", "<u2", config.csi2_maps_count),
                    (
                        "csi2Maps_sumOfPrmSizes",
                        ("u1", (len(csi_sums),)),
                        csi_sums,
                    ),
                    (
                        "csi2Maps_bufferStartIdxs",
                        ("<u4", (len(csi_starts),)),
                        csi_starts,
                    ),
                    ("csi2Maps_buffer", ("<u2", (len(csi_buffer),)), csi_buffer),
                ]
            ),
        )
        # Per-TB backend, CSI-Part2, DMRS, DTX, DFT-s-OFDM, and CFO controls.
        legacy_csi2 = bool(config.pdu_bitmap & (1 << 5) and config.csi_part2_flag)
        _unused_csi2_present = bool(config.csi_part2_flag)
        csi2_part1_counts = [0] * 16
        csi2_parameter_sizes = [0] * 64
        csi2_parameter_offsets = [0] * 64
        csi2_map_indices = [0] * 16
        if config.csi2_fapi_v3_enabled:
            (
                csi2_part1_counts,
                csi2_parameter_sizes,
                csi2_parameter_offsets,
                csi2_map_indices,
            ) = _padded_fapi_v3_csi2_fields(config)
        elif legacy_csi2:
            csi2_part1_counts[0] = 1
            csi2_parameter_sizes[0] = config.rank_bit_size
            csi2_parameter_offsets[0] = config.rank_bit_offset
        artifact.create_dataset(
            "tb_pars",
            data=_compound(
                [
                    ("nRnti", "<u4", config.rnti),
                    ("numLayers", "<u4", config.allocation.layers),
                    ("startSym", "<u4", config.allocation.start_symbol_one_based - 1),
                    ("numSym", "<u4", config.allocation.symbol_count),
                    ("userGroupIndex", "<u4", config.ue_group_index),
                    ("dataScramId", "<u4", config.data_scrambling_identity),
                    ("mcsTableIndex", "<u4", config.coding.mcs_table),
                    ("mcsIndex", "<u4", config.coding.mcs_index),
                    ("rv", "<u4", config.coding.redundancy_version),
                    ("ndi", "<u4", new_data_indicator),
                    ("nTbByte", "<u4", config.coding.transport_block_size // 8),
                    ("nCb", "<u4", config.coding.code_blocks),
                    ("I_LBRM", "u1", int(config.coding.lbrm_enabled)),
                    ("maxLayers", "u1", 4),
                    ("maxQm", "u1", config.max_modulation_order),
                    ("n_PRB_LBRM", "<u2", config.lbrm_resource_blocks),
                    ("qamModOrder", "u1", config.coding.modulation_order),
                    ("targetCodeRate", "<u2", int(config.coding.target_code_rate * 10)),
                    ("nBitsHarq", "<u2", config.harq_ack_bit_length),
                    ("nBitsCsi1", "<u2", config.csi_part1_bit_length),
                    ("pduBitmap", "<u2", config.pdu_bitmap),
                    ("alphaScaling", "u1", int(config.alpha_scaling)),
                    ("betaOffsetHarqAck", "u1", int(config.beta_offset_harq_ack)),
                    ("betaOffsetCsi1", "u1", int(config.beta_offset_csi1)),
                    ("betaOffsetCsi2", "u1", int(config.beta_offset_csi2)),
                    ("nPart1Prms", ("u1", (16,)), csi2_part1_counts),
                    ("prmSizes", ("u1", (64,)), csi2_parameter_sizes),
                    ("prmOffsets", ("<u2", (64,)), csi2_parameter_offsets),
                    ("csi2sizeMapIdx", ("<u2", (16,)), csi2_map_indices),
                    (
                        "nCsi2Reports",
                        "<u2",
                        (
                            config.csi2_report_count
                            if config.csi2_fapi_v3_enabled
                            else 1
                            if legacy_csi2
                            else 0
                        ),
                    ),
                    ("flagCsiPart2", "<u2", config.csi_part2_flag),
                    ("rankBitOffset", "u1", config.rank_bit_offset),
                    ("rankBitSize", "u1", config.rank_bit_size),
                    (
                        "dmrsAddlPosition",
                        "<u4",
                        len(config.dmrs.symbols) // config.dmrs.max_length - 1,
                    ),
                    ("dmrsMaxLength", "<u4", config.dmrs.max_length),
                    ("dmrsScramId", "<u4", config.dmrs.scrambling_identity),
                    ("nSCID", "<u4", config.dmrs.scid),
                    (
                        "dmrsPortBmsk",
                        "<u4",
                        sum(1 << (int(port) - 1) for port in config.dmrs.port_indices),
                    ),
                    ("dmrsSymLocBmsk", "<u4", _lsb_bitmask(config.dmrs.symbols)),
                    ("rssiSymLocBmsk", "<u4", _lsb_bitmask(config.dmrs.symbols)),
                    ("numDmrsCdmGrpsNoData", "u1", config.dmrs.cdm_groups_without_data),
                    ("DTXthreshold", "<f4", config.receiver.uci_dtx_threshold),
                    ("enableTfPrcd", "u1", int(config.transform_precoding)),
                    ("puschIdentity", "u1", config.pusch_identity),
                    ("N_slot_frame", "u1", 10 * 2**config.carrier.numerology),
                    ("N_symb_slot", "u1", config.carrier.symbols_per_slot),
                    ("groupOrSequenceHopping", "u1", config.group_or_sequence_hopping),
                    ("lowPaprGroupNumber", "u1", low_papr_group),
                    ("lowPaprSequenceNumber", "<u2", low_papr_sequence),
                    ("foForgetCoeff", "<f4", config.fo_forget_coefficient),
                    (
                        "ldpcEarlyTerminationPerUe",
                        "<f4",
                        int(
                            config.receiver.ldpc_dmi_method == 2
                            and config.receiver.ldpc_early_termination_per_ue_enabled
                        ),
                    ),
                    (
                        "ldpcMaxNumItrPerUe",
                        "<f4",
                        config.receiver.ldpc_max_iterations_per_ue,
                    ),
                ]
            ),
        )
        # UE-group allocation and UCI output-buffer layout.
        artifact.create_dataset(
            "ueGrp_pars",
            data=_compound(
                [
                    ("nUes", "<u2", 1),
                    ("UePrmIdxs", "<u2", 0),
                    (
                        "startPrb",
                        "<u2",
                        (config.allocation.bwp_start + config.allocation.rb_start),
                    ),
                    ("nPrb", "<u2", config.allocation.rb_size),
                    (
                        "StartSymbolIndex",
                        "u1",
                        config.allocation.start_symbol_one_based - 1,
                    ),
                    ("NrOfSymbols", "u1", config.allocation.symbol_count),
                    ("prgSize", "<u2", _artifact_prg_size(config)),
                    (
                        "enablePerPrgChEst",
                        "<u2",
                        int(config.per_prg_channel_estimation_enabled),
                    ),
                    ("dmrsSymLocBmsk", "<u2", _lsb_bitmask(config.dmrs.symbols)),
                    ("rssiSymLocBmsk", "<u2", _lsb_bitmask(config.dmrs.symbols)),
                    ("nUplinkStreams", "<f8", (rx.receive_grid.shape[-1])),
                ]
            ),
        )
        artifact.create_dataset(
            "reference_uci_pars",
            data=_compound(
                [
                    ("G_harq", "<u4", g_harq),
                    ("G_harq_rvd", "<u4", g_harq_reserved),
                    ("G_csi1", "<u4", g_csi1),
                    ("G_csi2", "<u4", g_csi2),
                    ("nBitsCsi2", "<u2", config.csi_part2_bit_length),
                    ("G", "<u4", g_ulsch),
                    ("harqRvdFlag", "u1", 1),
                ]
            ),
        )
        harq_bytes = (config.harq_ack_bit_length + 7) // 8
        csi1_bytes = (config.csi_part1_bit_length + 7) // 8
        csi2_bytes = (config.csi_part2_bit_length + 7) // 8
        harq_polar = int(config.harq_ack_bit_length > 11)
        csi1_polar = int(config.csi_part1_bit_length > 11)
        artifact.create_dataset(
            "ue_refBufferOffsets",
            data=_compound(
                [
                    ("harqPayloadByteOffset", "<u4", 0),
                    ("nHarqBytes", "<u4", harq_bytes),
                    ("harqCrcFlagOffset", "<u4", 0),
                    (
                        "csi1PayloadByteOffset",
                        "<u4",
                        harq_bytes if config.csi_part1_bit_length else 0,
                    ),
                    ("nCsi1Bytes", "<u4", csi1_bytes),
                    (
                        "csi1CrcFlagOffset",
                        "<u4",
                        harq_polar if config.csi_part1_bit_length > 11 else 0,
                    ),
                    (
                        "csi2PayloadByteOffset",
                        "<u4",
                        harq_bytes + csi1_bytes if config.csi_part2_bit_length else 0,
                    ),
                    ("nCsi2Bytes", "<u4", csi2_bytes),
                    (
                        "csi2CrcFlagOffset",
                        "<u4",
                        harq_polar + csi1_polar
                        if config.csi_part2_bit_length > 11
                        else 0,
                    ),
                ]
            ),
        )
        # Decoded transport block, CRC, and code-block error references.
        decoded_payload = rx.decoded_transport_block.detach().cpu().numpy()
        decoded_with_crc = rx.trace["decoded_transport_with_crc"].detach().cpu().numpy()
        artifact.create_dataset(
            "tb_data",
            data=_packed_bits(decoded_with_crc, pad_to_32=True).reshape(-1, 1),
        )
        artifact.create_dataset(
            "tb_payload",
            data=_packed_bits(decoded_payload, pad_to_32=True).reshape(-1, 1),
        )
        artifact.create_dataset(
            "tbErr",
            data=np.asarray(
                [[int(rx.transport_block_error) if data_present else 0]],
                dtype="<u4",
            ),
        )
        artifact.create_dataset(
            "cbErr0",
            data=(
                np.full(
                    (1, config.coding.code_blocks),
                    int(rx.transport_block_error),
                    dtype="<u4",
                )
                if data_present
                else np.zeros((0, 0), dtype="<u4")
            ),
        )
    return path
