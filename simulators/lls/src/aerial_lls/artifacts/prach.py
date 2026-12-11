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

"""LLS PRACH GenTV artifact writers.

Tensor materialization happens only at this terminal boundary; the accepted
TX/channel/RX path remains GPU resident.
"""

from __future__ import annotations

import math
from copy import deepcopy
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from aerial_lls.artifacts.serialization.hdf5_write_nv import (
    create_h5_file,
    prepare_artifact_path,
)
from aerial_lls.channel import bfp_roundtrip, complex_fp16nv, fixed_point_roundtrip
from aerial_lls.common import ofdm_demodulate
from aerial_lls.fronthaul.compression import fp16nv as fp16nv
from aerial_lls.fronthaul.compression import oran_compress, oran_fixed_point
from aerial_lls.prach import PrachCaseConfig, PrachCaseResult, prach_slot_span
from aerial_lls.runtime import ThreefryStream

from .config_yaml import write_config_document


def _complex32(value: Any) -> np.ndarray:
    source = np.asarray(value, dtype=np.complex64)
    output = np.empty(source.shape, dtype=np.dtype([("re", "<f4"), ("im", "<f4")]))
    output["re"], output["im"] = source.real, source.imag
    return output


def _complex16(value: Any) -> np.ndarray:
    source = np.asarray(value, dtype=np.complex64)
    output = np.empty(source.shape, dtype=np.dtype([("re", "<f2"), ("im", "<f2")]))
    output["re"] = source.real.astype(np.float16)
    output["im"] = source.imag.astype(np.float16)
    return output


def _compound(fields: list[tuple[str, Any, Any]]) -> np.ndarray:
    dtype = np.dtype([(name, spec) for name, spec, _ in fields])
    output = np.zeros((1,), dtype=dtype)
    for name, _spec, value in fields:
        output[name][0] = value
    return output


def _matrix(value: Any, dtype: Any) -> np.ndarray:
    raw = np.asarray(value)
    if np.dtype(dtype).kind == "u":
        raw = np.clip(raw, 0, np.iinfo(dtype).max)
    return np.asarray(raw, dtype=dtype).reshape(-1, 1)


def _matlab_round(value: float) -> int:
    value = float(value)
    if not np.isfinite(value):
        return 0
    return int(np.floor(value + 0.5)) if value >= 0 else int(np.ceil(value - 0.5))


def _digital_bf_interfaces(config: PrachCaseConfig, occasion: Any) -> int:
    value = occasion.digital_bf_interfaces
    return config.carrier.gnb_antennas if value is None else int(value)


def _lls_fast_ul_grids(
    result: PrachCaseResult, slot: int
) -> tuple[np.ndarray, np.ndarray]:
    """Apply LLS fast RX projection order before host materialization."""

    carrier = result.config.carrier
    begin = slot * carrier.samples_per_slot
    end = (slot + 1) * carrier.samples_per_slot
    regular = ofdm_demodulate(
        result.raw_receive_samples[begin:end],
        subcarriers=carrier.subcarriers,
        symbols_per_slot=14,
        fft_size=carrier.fft_size,
        cp_long=carrier.cp_long,
        cp_short=carrier.cp_short,
        numerology=carrier.numerology,
        slot_index=slot % 2**carrier.numerology,
    )
    # gNbUlPhyDetSig first applies fp16, retains that value for FAPI's
    # uncompensated compression buffers, applies the selected cuPHY ingress
    # quantizer, and finally applies fp16 once more to X_tf.
    uncompensated = complex_fp16nv(regular, 2).to(regular.dtype)
    projected = uncompensated
    if result.config.fixed_point_width:
        projected = fixed_point_roundtrip(
            projected, iq_width=result.config.fixed_point_width
        )
    elif result.config.bfp_width != 16:
        projected = bfp_roundtrip(
            projected,
            iq_width=result.config.bfp_width,
            maximum_resource_elements=carrier.subcarriers,
        )
    projected = complex_fp16nv(projected, 2).to(regular.dtype)
    return (
        projected.detach().cpu().numpy(),
        uncompensated.detach().cpu().numpy(),
    )


def prach_config_document(config: PrachCaseConfig) -> dict[str, Any]:
    from .config_yaml import runtime_config_template

    document = runtime_config_template(rng_seed=config.case_id)
    document["testAlloc"].update(
        {
            "dl": 0,
            "ul": 1,
            "ssb": 0,
            "pdcch": 0,
            "pdsch": 0,
            "csirs": 0,
            "prach": len(config.scheduled_occasions),
            "pucch": 0,
            "pusch": 0,
            "srs": 0,
            "bfw": 0,
        }
    )
    carrier = document["carrier"]
    carrier.update(
        {
            "duplex": config.carrier.duplex,
            "mu": config.carrier.numerology,
            "N_grid_size_mu": config.carrier.grid_resource_blocks,
            "N_ID_CELL": config.carrier.cell_identity,
            "Nant_gNB": config.carrier.gnb_antennas,
            "Nant_UE": 1,
            # initSysPar's ordinary PRACH setup retains four fronthaul ports even
            # when the test case changes the physical receive-antenna count.
            "N_FhPort_DL": 4,
            "N_FhPort_UL": 4,
        }
    )
    initialization_stream = ThreefryStream(config.case_id, device="cpu")
    document["ssb"]["mib"] = initialization_stream.payload_bits(24).tolist()
    document["pdcch"][0]["DCI"][0]["Payload"] = initialization_stream.payload_bits(
        45
    ).tolist()
    base = document["prach"][0]
    document["prach"] = []
    for occasion in config.occasions:
        value = deepcopy(base)
        value.update(
            {
                "configurationIndex": occasion.configuration_index,
                "restrictedSet": occasion.restricted_set,
                "rootSequenceIndex": occasion.root_sequence_index,
                "zeroCorrelationZone": occasion.zero_correlation_zone,
                "n_RA_start": occasion.n_ra_start,
                "msg1_FDM": occasion.msg1_fdm,
                "N_nc": occasion.noncoherent_accumulations,
                "prmbIdx": occasion.preamble_index,
                "digBFInterfaces": _digital_bf_interfaces(config, occasion),
                "beamIdx": (
                    occasion.beam_indices[0]
                    if len(occasion.beam_indices) == 1
                    else list(occasion.beam_indices)
                ),
                "allSubframes": int(occasion.all_subframes),
                "force_thr0": occasion.force_threshold,
                "idxUE": (
                    occasion.ue_indices[0]
                    if len(occasion.ue_indices) == 1
                    else list(occasion.ue_indices)
                ),
            }
        )
        document["prach"].append(value)
    base_channel = document["Chan"][0]
    document["Chan"] = []
    for channel in config.channels:
        value = deepcopy(base_channel)
        value.update(
            {
                "type": "AWGN",
                "SNR": channel.snr_db,
                "delay": channel.delay_seconds,
                "CFO": channel.cfo_hz,
                "gain": channel.gain,
            }
        )
        document["Chan"].append(value)
    control = document["SimCtrl"]
    control.update(
        {
            "N_UE": config.ue_count,
            "N_frame": 1,
            "N_slot_run": 0 if config.disabled else config.logical_slot_count,
            "timeDomainSim": 1,
            "BFPforCuphy": config.bfp_width,
            "FixedPointforCuphy": config.fixed_point_width,
            "forceRxZero": int(config.force_receive_zero),
        }
    )
    control["alg"].update(
        {
            "enableCfoEstimation": 1,
            "enableCfoCorrection": 1,
            "enableToEstimation": 1,
            "TdiMode": 1,
        }
    )
    prefix = "disabled_" if config.disabled else ""
    control["genTV"].update(
        {
            "enable": 1,
            "enableUE": 1,
            "genYamlCfg": 0,
            "TVname": f"{prefix}TVnr_{config.case_id:04d}",
            "slotIdx": (
                config.slot_indices[0]
                if len(config.slot_indices) == 1
                else list(config.slot_indices)
            ),
        }
    )
    control["oranComp"]["Nre_max"] = config.carrier.subcarriers
    document["pusch"][0].update(
        {
            "RNTI": 46,
            "mcsIndex": 27,
            "dataScramblingId": 41,
            "DmrsScramblingId": 41,
            "rbStart": 120,
            "rbSize": 100,
            "NrOfSymbols": 8,
            "seed": 0,
        }
    )
    return document


def write_prach_config_yaml(path: Path | str, config: PrachCaseConfig) -> Path:
    return write_config_document(path, prach_config_document(config))


def write_prach_ue_cuphy(
    path: Path | str, result: PrachCaseResult, transmitter_index: int
) -> Path:
    tx = result.transmitters[transmitter_index]
    return write_prach_ue_transmit(
        path, result.occasions[tx.occasion_index].derived, tx
    )


def write_prach_ue_transmit(path: Path | str, derived: Any, tx: Any) -> Path:
    """Serialize one native PRACH TX product without a full case result."""

    output = prepare_artifact_path(path)
    params = _compound(
        [
            ("L_RA", "<u4", derived.l_ra),
            ("C_v", "<u4", tx.cyclic_shift),
            ("u", "<u4", tx.root_index),
            ("Nrep", "<f8", tx.stored_repetitions),
        ]
    )
    with create_h5_file(output) as artifact:
        artifact.create_dataset("PrachParams", data=params)
        grid = tx.frequency_grid.detach().cpu().numpy().T
        artifact.create_dataset("X_tf", data=_complex32(grid))
    return output


def write_prach_gnb_cuphy(
    path: Path | str,
    result: PrachCaseResult,
    *,
    compression_widths: tuple[int, ...] = (14, 9),
) -> Path:
    output = prepare_artifact_path(path)
    config = result.config
    with create_h5_file(output) as artifact:
        # Static cell parameters (saveTV_prach in detPrach.m).
        artifact.create_dataset(
            "nPrach", data=np.asarray([[len(result.occasions)]], dtype="<u4")
        )
        first = config.occasions[0]
        artifact.create_dataset(
            "PrachCellStatPrms",
            data=_compound(
                [
                    ("N_ant", "<u4", config.carrier.gnb_antennas),
                    ("FR", "<u4", 1),
                    ("duplex", "<u4", config.carrier.duplex),
                    ("mu", "<u4", config.carrier.numerology),
                    ("configurationIndex", "<u4", first.configuration_index),
                    ("restrictedSet", "<u4", first.restricted_set),
                ]
            ),
        )
        # Per-occasion cuPHY parameters, detector references, and decisions.
        for index, (occasion, accepted) in enumerate(
            zip(config.scheduled_occasions, result.occasions, strict=True)
        ):
            derived = accepted.derived
            detector = accepted.detector_parameters
            detection = accepted.detection
            suffix = f"_{index}"
            artifact.create_dataset(
                "prachCuphyParams" + suffix,
                data=_compound(
                    [
                        ("prachRootSequenceIndex", "<u4", occasion.root_sequence_index),
                        ("prachZeroCorrConf", "<u4", occasion.zero_correlation_zone),
                        ("startRaSym", "<u4", derived.starting_symbol),
                        ("N_CP_RA", "<u4", int(derived.n_cp_ra_tc)),
                        ("K", "<u4", int(derived.k)),
                        ("k1", "<u4", max(0, int(derived.k1))),
                        ("N_u", "<u4", int(derived.n_u_tc)),
                        ("n_slot_RA_sel", "<u4", derived.selected_slot),
                        ("force_thr0", "<f4", occasion.force_threshold),
                    ]
                ),
            )
            artifact.create_dataset(
                "prachParams" + suffix,
                data=_compound(
                    [
                        ("L_RA", "<u4", derived.l_ra),
                        ("uCount", "<u4", len(detector.root_starts)),
                        ("N_rep", "<u4", derived.n_rep),
                        ("Nfft", "<u4", detector.nfft),
                        ("thr0", "<f4", detector.threshold),
                        ("N_nc", "<u4", detector.noncoherent_accumulations),
                        ("kBar", "<u4", derived.k_bar),
                        ("delta_f_RA", "<u4", int(derived.delta_f_ra_hz)),
                        ("N_CS", "<u4", derived.n_cs),
                        ("mu", "<u4", config.carrier.numerology),
                        ("N_ant", "<u4", config.carrier.gnb_antennas),
                        ("startRaSym", "<u4", derived.starting_symbol),
                        ("N_CP_RA", "<u4", int(derived.n_cp_ra_tc)),
                        ("K", "<u4", int(derived.k)),
                        ("k1", "<i4", int(derived.k1)),
                        ("N_u", "<u4", int(derived.n_u_tc)),
                        ("n_slot_RA_sel", "<u4", derived.selected_slot),
                    ]
                ),
            )
            oran = accepted.oran_samples.detach().cpu().numpy().T
            artifact.create_dataset("y_uv_rx" + suffix, data=_complex16(oran))
            detected = detection.detected_indices.detach().cpu().numpy()
            peaks = detection.peak_values.detach().cpu().numpy()
            delays = detection.delay_samples.detach().cpu().numpy().astype(
                np.float64
            ) / (detector.nfft * derived.delta_f_ra_hz)
            artifact.create_dataset(
                "detIdx" + suffix, data=_matrix(len(detected), "<u4")
            )
            artifact.create_dataset(
                "prmbIdx_det" + suffix,
                data=_matrix(detected if len(detected) else -1, "<u4"),
            )
            artifact.create_dataset(
                "delay_time_det" + suffix,
                data=_matrix(delays if len(detected) else 0, "<f4"),
            )
            artifact.create_dataset(
                "peak_det" + suffix, data=_matrix(peaks if len(detected) else 0, "<f4")
            )
            artifact.create_dataset(
                "rssi_det" + suffix,
                data=_matrix(float(detection.rssi_db.detach().cpu()), "<f4"),
            )
            antenna_rssi = detection.antenna_rssi_db.detach().cpu().numpy()
            artifact.create_dataset(
                "numAnt" + suffix, data=_matrix(len(antenna_rssi), "<u4")
            )
            artifact.create_dataset(
                "antRssi_det" + suffix, data=_matrix(antenna_rssi, "<f4")
            )
            artifact.create_dataset(
                "noise_det" + suffix,
                data=_matrix(float(detection.noise_db.detach().cpu()), "<f4"),
            )
            artifact.create_dataset(
                "prachFalseAlarmTest" + suffix, data=_matrix(0, "<u4")
            )
    return output


def _write_precoding_matrices(artifact: h5py.File) -> None:
    dimensions = [
        (1, 2),
        (1, 2),
        (1, 4),
        (1, 4),
        (2, 2),
        (2, 2),
        (2, 4),
        (2, 4),
        (3, 4),
        (3, 4),
        (4, 4),
        (4, 4),
        (1, 2),
        (4, 4),
        (1, 4),
    ]
    real = [
        [0.70703125, 0],
        [0.70703125, 0],
        [0.5, 0, -0.5, 0],
        [0.5, 0, 0, -0.5],
        [0.5, 0.5, 0.5, -0.5],
        [0.5, 0, 0.5, 0],
        [0.353515625, 0, 0.353515625, 0, 0.353515625, 0, -0.353515625, 0],
        [0.353515625, 0, 0, 0.353515625, 0.353515625, 0, 0, -0.353515625],
        [
            0.28857421875,
            -0.28857421875,
            0.28857421875,
            -0.28857421875,
            0.28857421875,
            0.28857421875,
            0.28857421875,
            0.28857421875,
            0.28857421875,
            -0.28857421875,
            -0.28857421875,
            0.28857421875,
        ],
        [
            0.28857421875,
            -0.28857421875,
            0,
            0,
            0.28857421875,
            0.28857421875,
            0,
            0,
            0.28857421875,
            -0.28857421875,
            0,
            0,
        ],
        [
            0.25,
            0.25,
            0.25,
            0.25,
            0.25,
            -0.25,
            0.25,
            -0.25,
            0.25,
            0.25,
            -0.25,
            -0.25,
            0.25,
            -0.25,
            -0.25,
            0.25,
        ],
        [0.25, 0.25, 0, 0, 0.25, -0.25, 0, 0, 0.25, 0.25, 0, 0, 0.25, -0.25, 0, 0],
        [1, 1],
        [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
        [1, 0, 1, 0],
    ]
    imag = [
        [0, 0.70703125],
        [0, -0.70703125],
        [0, 0.5, 0, -0.5],
        [0, 0.5, 0.5, 0],
        [0, 0, 0, 0],
        [0, 0.5, 0, -0.5],
        [0, -0.353515625, 0, -0.353515625, 0, -0.353515625, 0, 0.353515625],
        [0, -0.353515625, 0.353515625, 0, 0, -0.353515625, -0.353515625, 0],
        [0] * 12,
        [
            0,
            0,
            0.28857421875,
            -0.28857421875,
            0,
            0,
            0.28857421875,
            0.28857421875,
            0,
            0,
            -0.28857421875,
            0.28857421875,
        ],
        [0] * 16,
        [0, 0, 0.25, 0.25, 0, 0, 0.25, -0.25, 0, 0, -0.25, -0.25, 0, 0, -0.25, 0.25],
        [0, 0],
        [0] * 16,
        [0] * 4,
    ]
    for index, ((layers, ports), re, im) in enumerate(
        zip(dimensions, real, imag, strict=True), 1
    ):
        artifact.create_dataset(
            f"PM{index}_dim",
            data=_compound([("nLayers", "<u4", layers), ("nPorts", "<u4", ports)]),
        )
        artifact.create_dataset(
            f"PM{index}_coef_real", data=np.asarray([re], dtype="<f2")
        )
        artifact.create_dataset(
            f"PM{index}_coef_imag", data=np.asarray([im], dtype="<f2")
        )
    artifact.create_dataset("nPM", data=np.asarray([[15.0]], dtype="<f8"))


def _write_csi_maps(artifact: h5py.File) -> None:
    dtype = np.dtype(
        [
            ("numPart1Params", "u1"),
            ("sizesPart1Params", h5py.vlen_dtype(np.dtype("u1"))),
            ("mapBitWidth", "u1"),
            ("map", h5py.vlen_dtype(np.dtype("<u2"))),
        ]
    )
    values = np.empty((4,), dtype=dtype)
    rows = [
        (1, [2], 2, [5, 5, 4, 4]),
        (2, [1, 2], 3, [4, 8, 10, 5, 2, 11, 20, 8]),
        (1, [2], 2, [8, 8, 3, 3]),
        (1, [2], 2, [5, 7, 8, 11]),
    ]
    for index, (count, sizes, width, mapping) in enumerate(rows):
        values[index] = (
            count,
            np.asarray(sizes, dtype="u1"),
            width,
            np.asarray(mapping, dtype="<u2"),
        )
    artifact.create_dataset("csi2MapPrms", data=values)
    artifact.create_dataset("nCsi2Maps", data=np.asarray([[4.0]], dtype="<f8"))


def _write_alg_config(
    artifact: h5py.File,
    *,
    srs_estimator: int = 0,
    srs_normalization: int = 1,
    srs_constant_scaler: int = 32768,
) -> None:
    fields = [
        ("enableRssiMeas", "<u4", 1),
        ("enableSinrMeas", "<u4", 1),
        ("enableIrc", "<u4", 1),
        ("Rww_regularizer_val", "<u4", 0),
        ("enable_nCov_shrinkage", "<u4", 1),
        ("nCov_shrinkage_method", "<u4", 0),
        ("pusch_sinr_selector", "<u4", 1),
        ("LDPC_maxItr", "<u4", 10),
        ("LDPC_enableEarlyTerm", "<u4", 0),
        ("LDPC_earlyTermAlg", ("<u4", (6,)), list(map(ord, "SAFEET"))),
        ("LDPC_earlyTerm_NBF_num_consecutive_itr", "<u4", 2),
        ("LDPC_earlyTerm_SAFEET_badItrThres", "<u4", 2),
        ("LDPC_flags", "<u4", 2),
        ("LDPC_DMI_method", "<u4", 1),
        ("LDPC_DMI_ML_confidence_thres", "<u4", 0),
        ("LDPC_DMI_LUT_SNRmargin_dB", "<u4", 0),
        ("LDPC_DMI_LUT_numItr_vec", ("<u4", (2,)), [10, 7]),
        ("LDPC_use_5Gtoolbox_flag", "<u4", 0),
        ("tdi1_alg", ("<u4", (9,)), list(map(ord, "linInterp"))),
        ("ChEst_use_vPRBs", "<u4", 0),
        ("enableEarlyHarq", "<u4", 1),
        ("lastEarlyHarqSymZeroIndexed", "<u4", 3),
        ("dft_s_ofdm_enable_bluestein_fft", "<u4", 1),
        (
            "dft_s_ofdm_bluestein_fft_size_lut_row1",
            ("<u4", (7,)),
            [5, 10, 21, 42, 85, 170, 270],
        ),
        (
            "dft_s_ofdm_bluestein_fft_size_lut_row2",
            ("<u4", (7,)),
            [128, 256, 512, 1024, 2048, 4096, 8192],
        ),
        ("ChEst_alg_selector", "<u4", 1),
        ("ChEst_MMSE_w_delay_and_spread_est_opt", "<u4", 2),
        ("ChEst_enable_update_W", "<u4", 0),
        ("ChEst_enable_quantize_delay_spread_est", "<u4", 1),
        ("ChEst_quantize_levels_delay_spread_est", ("<u4", (4,)), [0, 0, 0, 0]),
        ("pusch_equalizer_bias_corr_limit", "<u4", 10),
        ("srs_chEst_alg_selector", "<u4", srs_estimator),
        ("srs_chEst_toL2_normalization_algo_selector", "<u4", srs_normalization),
        ("srs_chEst_toL2_constant_scaler", "<u4", srs_constant_scaler),
        ("fakeSNRdBForZf", "<u4", 36),
        ("enableCfoEstimation", "<u4", 1),
        ("enableCfoCorrection", "<u4", 1),
        ("enableWeightedAverageCfo", "<u4", 0),
        ("enableToEstimation", "<u4", 1),
        ("enableToCorrection", "<u4", 0),
        ("enableDftSOfdm", "<u4", 0),
        ("TdiMode", "<u4", 1),
        ("TdiModePf3", "<u4", 1),
        ("dtxModePf2", "<u4", 1),
        ("dtxModePf3", "<u4", 1),
        ("dtxModeUciOnPusch", "<u4", 1),
        ("listLength", "<u4", 8),
        ("enablePrcdBf", "<u4", 0),
        ("enable_get_genie_meas", "<u4", 0),
        ("enable_use_genie_nCov", "<u4", 0),
        (
            "genie_nCov_method",
            ("<u4", (23,)),
            list(map(ord, "genie_interfNoise_based")),
        ),
        ("enable_sphere_decoder", "<u4", 0),
        ("enable_use_genie_channel_for_equalizer", "<u4", 0),
        ("enable_avg_nCov_prbs_fd", "<u4", 0),
        ("win_size_avg_nCov_prbs_fd", "<u4", 3),
        ("threshold_avg_nCov_prbs_fd_dB", "<u4", 3),
        ("enable_instant_equ_coef_cfo_corr", "<u4", 1),
        ("bfwPowerNormAlg_selector", "<u4", 1),
        ("enablePerPrgChEst", "<u4", 0),
    ]
    artifact.create_dataset("Alg_Config", data=_compound(fields))


def write_prach_fapi(path: Path | str, result: PrachCaseResult) -> Path:
    output = prepare_artifact_path(path)
    config = result.config
    carrier = config.carrier
    last_occasion = result.occasions[-1]
    slot = (
        last_occasion.start_slot
        + prach_slot_span(last_occasion.derived.preamble_format, carrier.numerology)
        - 1
    )
    regular, regular_uncompensated = _lls_fast_ul_grids(result, slot)
    _unused_receive = regular.transpose(2, 1, 0)
    compressed, _ = oran_compress(
        regular_uncompensated,
        1,
        maximum_resource_elements=carrier.subcarriers,
    )
    with create_h5_file(output) as artifact:
        # Global and cell configuration (saveTV_FAPI.m).
        artifact.create_dataset("SFN", data=np.zeros((1, 1), dtype="<u4"))
        artifact.create_dataset(
            "BFPforCuphy", data=np.asarray([[config.bfp_width]], dtype="<u4")
        )
        artifact.create_dataset(
            "FixedPointforCuphy",
            data=np.asarray([[config.fixed_point_width]], dtype="<u4"),
        )
        artifact.create_dataset("fhMsgMode", data=np.zeros((1, 1), dtype="<u4"))
        bandwidth = int(
            math.ceil(
                carrier.grid_resource_blocks
                * 12
                * carrier.subcarrier_spacing_hz
                / 1e6
                / 5
            )
            * 5
        )
        artifact.create_dataset(
            "Cell_Config",
            data=_compound(
                [
                    ("dlGridSize", "<u4", carrier.grid_resource_blocks),
                    ("ulGridSize", "<u4", carrier.grid_resource_blocks),
                    ("dlBandwidth", "<u4", bandwidth),
                    ("ulBandwidth", "<u4", bandwidth),
                    ("numTxAnt", "<u4", carrier.gnb_antennas),
                    ("numRxAnt", "<u4", carrier.gnb_antennas),
                    ("numRxAntSrs", "<u4", 4),
                    ("numTxPort", "<u4", carrier.gnb_antennas),
                    ("numRxPort", "<u4", carrier.gnb_antennas),
                    ("mu", "<u4", carrier.numerology),
                    ("phyCellId", "<u4", carrier.cell_identity),
                    ("dmrsTypeAPos", "<u4", 2),
                    ("FrameDuplexType", "<u4", carrier.duplex),
                    ("enable_fapiv3_csi2_api", "<u4", 0),
                    ("ul_gain_calibration", "<f8", 48.68),
                    ("enable_codebook_BF", "<u4", 1),
                    ("max_amp_ul", "<f8", 65504.0),
                    ("enable_dynamic_BF", "<u4", 0),
                    ("enable_static_dynamic_beamforming", "<u4", 0),
                    ("negTV_enable", "<u4", 0),
                    ("pusch_seg0_Tchan_start_offset", "<f8", 1000.0),
                    ("pusch_seg0_Tchan_duration", "<f8", 4500.0),
                    ("pusch_seg1_Tchan_start_offset", "<f8", 1000.0),
                    ("pusch_seg1_Tchan_duration", "<f8", 2000.0),
                ]
            ),
        )
        # PRACH cell and receive-occasion configuration.
        first = config.occasions[0]
        first_derived = result.occasions[0].derived
        artifact.create_dataset(
            "Prach_Config",
            data=_compound(
                [
                    (
                        "prachSequenceLength",
                        "<u4",
                        1 if first_derived.l_ra == 139 else 0,
                    ),
                    ("prachSubCSpacing", "<u4", carrier.numerology),
                    ("restrictedSetConfig", "<u4", first.restricted_set),
                    ("numPrachFdOccasions", "<u4", first.msg1_fdm),
                    ("prachConfigIndex", "<u4", first.configuration_index),
                    ("SsbPerRach", "<u4", 0),
                    ("prachMultipleCarriersInABand", "<u4", 0),
                ]
            ),
        )
        artifact.create_dataset(
            "n_RO_Config", data=np.asarray([[first.msg1_fdm]], dtype="<u4")
        )
        for index, (occasion, accepted) in enumerate(
            zip(config.scheduled_occasions, result.occasions, strict=True), 1
        ):
            artifact.create_dataset(
                f"RO_Config_{index}",
                data=_compound(
                    [
                        ("prachRootSequenceIndex", "<u4", occasion.root_sequence_index),
                        ("numRootSequences", "<u4", 64),
                        (
                            "k1",
                            "<u4",
                            int(
                                (accepted.derived.k1 + carrier.grid_resource_blocks * 6)
                                / 12
                            ),
                        ),
                        ("prachZeroCorrConf", "<u4", occasion.zero_correlation_zone),
                        ("numUnusedRootSequences", "<u4", 0),
                    ]
                ),
            )
        # Common precoding, algorithm, and CSI-map tables.
        _write_precoding_matrices(artifact)
        _write_alg_config(artifact)
        _write_csi_maps(artifact)
        artifact.create_dataset(
            "enable_static_dynamic_beamforming", data=np.zeros((1, 1), dtype="<f8")
        )
        artifact.create_dataset(
            "nPdu", data=np.asarray([[len(result.occasions)]], dtype="<u4")
        )
        # Per-PDU detector references and FAPI indications.
        indication_index = 1
        for index, (occasion, accepted) in enumerate(
            zip(config.scheduled_occasions, result.occasions, strict=True), 1
        ):
            detection = accepted.detection
            detected = detection.detected_indices.detach().cpu().numpy()
            peaks = detection.peak_values.detach().cpu().numpy()
            # Reconstruct the translated detector's ordinary-double division
            # from integer lag samples.  CUDA's direct float64 division can
            # land on the opposite side of an exact half-step.
            delays = detection.delay_samples.detach().cpu().numpy().astype(
                np.float64
            ) / (accepted.detector_parameters.nfft * accepted.derived.delta_f_ra_hz)
            beams = occasion.beam_indices
            artifact.create_dataset(
                f"PDU{index}",
                data=_compound(
                    [
                        ("type", "<u4", 6),
                        ("physCellID", "<u4", carrier.cell_identity),
                        ("NumPrachOcas", "<u4", 1),
                        (
                            "prachFormat",
                            "<u4",
                            8
                            if accepted.derived.preamble_format == "B4"
                            else int(accepted.derived.preamble_format),
                        ),
                        ("numRa", "<u4", index - 1),
                        ("prachStartSymbol", "<u4", accepted.derived.starting_symbol),
                        ("numCs", "<u4", accepted.derived.n_cs),
                        ("numPRGs", "<u4", 1),
                        ("prgSize", "<u4", 12 if accepted.derived.l_ra == 139 else 70),
                        (
                            "digBFInterfaces",
                            "<u4",
                            _digital_bf_interfaces(config, occasion),
                        ),
                        (
                            "beamIdx",
                            "<u4" if len(beams) == 1 else ("<u4", (len(beams),)),
                            beams[0] if len(beams) == 1 else beams,
                        ),
                        ("prachPduIdx", "<u4", index),
                        ("lastPrachPdu", "<u4", int(index == len(result.occasions))),
                        ("idxInd", "<u4", indication_index),
                        ("nInd", "<u4", 1),
                    ]
                ),
            )
            prefix = f"PDU{index}"
            artifact.create_dataset(
                prefix + "_numPrmb", data=_matrix(len(detected), "<u4")
            )
            if len(detected):
                artifact.create_dataset(
                    prefix + "_prmbIdx", data=_matrix(detected, "<u4")
                )
                artifact.create_dataset(prefix + "_peak", data=_matrix(peaks, "<f4"))
                artifact.create_dataset(prefix + "_delay", data=_matrix(delays, "<f4"))
            rssi = float(detection.rssi_db.detach().cpu())
            noise = float(detection.noise_db.detach().cpu())
            ant_rssi = detection.antenna_rssi_db.detach().cpu().numpy()
            artifact.create_dataset(prefix + "_rssi", data=_matrix(rssi, "<f4"))
            artifact.create_dataset(
                prefix + "_numAnt", data=_matrix(len(ant_rssi), "<u4")
            )
            artifact.create_dataset(prefix + "_antRssi", data=_matrix(ant_rssi, "<f4"))
            artifact.create_dataset(prefix + "_noise", data=_matrix(noise, "<f4"))
            artifact.create_dataset(
                f"IND{indication_index}",
                data=_compound(
                    [
                        ("idxPdu", "<u4", index),
                        ("type", "<u4", 16),
                        ("SymbolIndex", "<u4", accepted.derived.starting_symbol),
                        ("SlotIndex", "<u4", slot % carrier.slots_per_frame),
                        ("FreqIndex", "<u4", index - 1),
                        # MATLAB saturates numeric-to-uint32 conversions instead of
                        # wrapping negative no-signal measurements.
                        (
                            "avgRssi",
                            "<u4",
                            min(0xFFFFFFFF, max(0, round((rssi + 64) / 0.5))),
                        ),
                        ("avgSnr", "<u4", 255),
                        (
                            "avgNoise",
                            "<u4",
                            min(0xFFFFFFFF, max(0, round(10 * (noise - 48.68 + 152)))),
                        ),
                        ("numPreamble", "<u4", len(detected)),
                    ]
                ),
            )
            if len(detected):
                tc = 1 / (480e3 * 4096)
                ta = np.asarray(
                    [
                        _matlab_round(value)
                        for value in delays / (16 * 64 * tc / 2**carrier.numerology)
                    ]
                )
                ta_ns = np.asarray(
                    [min(2005000, _matlab_round(value * 1e9)) for value in delays]
                )
                power = np.asarray(
                    [
                        _matlab_round(value)
                        for value in (10 * np.log10(peaks) + 140 - 48.68) * 1000
                    ]
                )
                artifact.create_dataset(
                    f"IND{indication_index}_preambleIndex",
                    data=_matrix(detected, "<u4"),
                )
                artifact.create_dataset(
                    f"IND{indication_index}_TimingAdvance", data=_matrix(ta, "<u4")
                )
                artifact.create_dataset(
                    f"IND{indication_index}_TimingAdvanceNano",
                    data=_matrix(ta_ns, "<u4"),
                )
                artifact.create_dataset(
                    f"IND{indication_index}_PreamblePwr", data=_matrix(power, "<u4")
                )
            indication_index += 1
        # Main UL grid and its FP16/BFP/fixed-point representations.
        artifact.create_dataset(
            "nPrach", data=np.asarray([[len(result.fapi_occasions)]], dtype="<u4")
        )
        if config.force_receive_zero:
            regular = np.zeros_like(regular)
            regular_uncompensated = np.zeros_like(regular_uncompensated)
            _unused_receive = regular.transpose(2, 1, 0)
            compressed, _ = oran_compress(
                regular_uncompensated,
                1,
                maximum_resource_elements=carrier.subcarriers,
            )
        # Per-occasion PRACH grids and compressed representations.
        for index, accepted in enumerate(result.fapi_occasions, 1):
            prach = accepted.oran_samples.detach().cpu().numpy().T
            uncomp = accepted.uncompensated_oran_samples.detach().cpu().numpy()
            packed, _ = oran_compress(
                uncomp, 1, maximum_resource_elements=carrier.subcarriers
            )
            artifact.create_dataset(
                f"X_tf_prach_{index}_fp16",
                data=_complex16(prach),
            )
            artifact.create_dataset(
                f"X_tf_prach_{index}_cSamples_bfp14", data=packed[0].T
            )
            artifact.create_dataset(
                f"X_tf_prach_{index}_cSamples_bfp9", data=packed[1].T
            )
            artifact.create_dataset(
                f"X_tf_prach_{index}_fx", data=oran_fixed_point(prach.T)
            )
        # Empty fronthaul-message lists for native PRACH campaigns.
        artifact.create_dataset("nMsg", data=np.zeros((1, 1), dtype="<u4"))
        artifact.create_dataset("nMsg_new", data=np.zeros((1, 1), dtype="<u4"))
    return output


__all__ = [
    "prach_config_document",
    "write_prach_config_yaml",
    "write_prach_fapi",
    "write_prach_gnb_cuphy",
    "write_prach_ue_cuphy",
    "write_prach_ue_transmit",
]
