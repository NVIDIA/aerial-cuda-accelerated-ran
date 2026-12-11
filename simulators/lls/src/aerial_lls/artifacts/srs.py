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

"""LLS SRS YAML, UE/gNB cuPHY, and FAPI TV writers."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import h5py as h5py
import numpy as np

from aerial_lls.artifacts.serialization.hdf5_write_nv import complex16 as _complex16
from aerial_lls.artifacts.serialization.hdf5_write_nv import complex32 as _complex32
from aerial_lls.artifacts.serialization.hdf5_write_nv import (
    compound_record as _compound,
)
from aerial_lls.artifacts.serialization.hdf5_write_nv import (
    create_h5_file,
    prepare_artifact_path,
)
from aerial_lls.fronthaul.compression import fp16nv, oran_compress, oran_fixed_point
from aerial_lls.runtime import ThreefryStream
from aerial_lls.srs import SrsCaseConfig, SrsCaseResult
from aerial_lls.srs.gentv_registry import DFT_GENTV_CASE_IDS
from aerial_lls.srs.receiver_tables import (
    derive_srs_receiver_tables,
    project_srs_corr_for_artifact,
)
from aerial_lls.srs.tables import SRS_BANDWIDTH_TABLE

from .config_yaml import write_config_document
from .prach import _write_alg_config, _write_csi_maps, _write_precoding_matrices


def srs_config_document(config: SrsCaseConfig) -> dict[str, Any]:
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
            "prach": 0,
            "pucch": 0,
            "pusch": 0,
            "srs": config.ue_count,
            "bfw": 0,
        }
    )
    c = document["carrier"]
    c.update(
        {
            "mu": config.carrier.numerology,
            "N_grid_size_mu": config.carrier.grid_resource_blocks,
            "N_grid_start_mu": 0,
            "N_ID_CELL": config.carrier.cell_identity,
            "Nant_gNB": config.carrier.gnb_antennas,
            "Nant_gNB_srs": config.carrier.gnb_srs_antennas,
            "Nant_UE": config.carrier.ue_antennas,
            "N_FhPort_DL": config.carrier.downlink_fronthaul_ports,
            "N_FhPort_UL": config.carrier.uplink_fronthaul_ports,
            "SFN_start": config.carrier.sfn_start,
        }
    )
    initialization_stream = ThreefryStream(config.case_id, device="cpu")
    document["ssb"]["mib"] = initialization_stream.payload_bits(24).tolist()
    document["pdcch"][0]["DCI"][0]["Payload"] = initialization_stream.payload_bits(
        45
    ).tolist()
    prototype = document["srs"][0]
    document["srs"] = []
    for index, p in enumerate(config.pdus):
        # LLS follows MATLAB's ``while ... append(struct())`` branch for
        # these cases.  The late-added rows therefore contain only the five
        # fields assigned after append; cloning the complete YAML prototype
        # gives the right numerical defaults but the wrong authored config.
        sparse_start = config.artifact_profile.srs_sparse_pdu_start
        if sparse_start is not None and index >= sparse_start:
            document["srs"].append(
                {
                    "RNTI": p.rnti,
                    "idxUE": p.ue_index,
                    "digBFInterfaces": p.digital_bf_interfaces,
                    "beamIdx": list(p.beam_indices),
                    "srsChestBufferIndex": p.estimate_buffer_index,
                }
            )
            continue
        value = deepcopy(prototype)
        value.update(
            {
                "RNTI": p.rnti,
                "BWPSize": p.bwp_size,
                "BWPStart": p.bwp_start,
                "numAntPorts": p.antenna_ports,
                "numSymbols": p.symbols,
                "numRepetitions": p.repetitions,
                "timeStartPosition": p.start_symbol,
                "configIndex": p.configuration_index,
                "sequenceId": p.sequence_id,
                "bandwidthIndex": p.bandwidth_index,
                "combSize": p.comb_size,
                "combOffset": p.comb_offset,
                "cyclicShift": p.cyclic_shift,
                "frequencyPosition": p.frequency_position,
                "frequencyShift": p.frequency_shift,
                "frequencyHopping": p.frequency_hopping,
                "groupOrSequenceHopping": p.group_or_sequence_hopping,
                "resourceType": p.resource_type,
                "Tsrs": p.periodicity,
                "Toffset": p.offset,
                "digBFInterfaces": p.digital_bf_interfaces,
                "beamIdx": list(p.beam_indices),
                "usage": p.usage,
                "idxUE": p.ue_index,
                "prgSize": p.prg_size,
                "srsChestBufferIndex": p.estimate_buffer_index,
            }
        )
        document["srs"].append(value)
    prototype_channel = document["Chan"][0]
    document["Chan"] = []
    yaml_channels = (
        config.channels[:1]
        if config.artifact_profile.srs_first_channel_only
        else config.channels
    )
    for ch in yaml_channels:
        value = deepcopy(prototype_channel)
        value.update(
            {
                "type": ch.channel_type,
                "SNR": ch.snr_db,
                "delay": ch.delay_seconds,
                "CFO": ch.cfo_hz,
                "gain": ch.gain,
            }
        )
        if ch.channel_type == "CDL":
            value.update(
                {
                    "DelayProfile": ch.delay_profile,
                    "DelaySpread": ch.delay_spread_seconds,
                }
            )
            if config.algorithm.estimator in (1, 2):
                value.update(
                    {
                        "gNB_AntPolarizationAngles": [0, 90],
                        "UE_AntPolarizationAngles": [0, 90],
                        "gNB_AntArraySize": [4, 8, 2],
                        "UE_AntArraySize": [1, 2, 2],
                        "gNB_AntPattern": "isotropic",
                        "UE_AntPattern": "isotropic",
                    }
                )
        document["Chan"].append(value)
    control = document["SimCtrl"]
    control.update(
        {
            "N_UE": config.ue_count,
            "N_frame": 1,
            "N_slot_run": config.slot_index + 1,
            "timeDomainSim": int(config.time_domain_simulation),
            "forceRxZero": int(config.force_receive_zero),
            "BFPforCuphy": config.bfp_width,
            "enable_dynamic_BF": int(config.dynamic_beamforming),
        }
    )
    control["alg"].update(
        {
            "enableCfoEstimation": 1,
            "enableCfoCorrection": 1,
            "enableToEstimation": 1,
            "TdiMode": 1,
            "srs_chEst_alg_selector": config.algorithm.estimator,
            "srs_chEst_toL2_normalization_algo_selector": config.algorithm.normalization,
            "srs_chEst_toL2_constant_scaler": config.algorithm.constant_scaler,
        }
    )
    tv_prefix = "disabled_TVnr" if config.case_id in DFT_GENTV_CASE_IDS else "TVnr"
    control["genTV"].update(
        {
            "enable": 1,
            "enableUE": 1,
            "genYamlCfg": 0,
            "TVname": f"{tv_prefix}_{config.case_id:04d}",
            "slotIdx": config.slot_index,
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


def write_srs_config_yaml(path: Path | str, config: SrsCaseConfig) -> Path:
    return write_config_document(path, srs_config_document(config))


def _srs_params(config: SrsCaseConfig, index: int) -> np.ndarray:
    p = config.pdus[index]
    c = config.carrier
    return _compound(
        [
            ("N_ap_SRS", "<u4", p.antenna_ports),
            ("N_symb_SRS", "<u4", p.symbols),
            ("R", "<u4", p.repetitions),
            ("K_TC", "<u4", p.comb_size),
            ("l0", "<u4", p.start_symbol),
            ("n_ID_SRS", "<u4", p.sequence_id),
            ("C_SRS", "<u4", p.configuration_index),
            ("B_SRS", "<u4", p.bandwidth_index),
            ("k_TC_bar", "<u4", p.comb_offset),
            ("n_SRS_cs", "<u4", p.cyclic_shift),
            ("n_RRC", "<u4", p.frequency_position),
            ("n_shift", "<u4", p.frequency_shift),
            ("b_hop", "<u4", p.frequency_hopping),
            ("resourceType", "<u4", p.resource_type),
            ("Tsrs", "<u4", p.periodicity),
            ("Toffset", "<u4", p.offset),
            ("groupOrSequenceHopping", "<u4", p.group_or_sequence_hopping),
            ("N_slot_frame", "<u4", c.slots_per_frame),
            ("N_symb_slot", "<u4", 14),
            ("idxSlotInFrame", "<u4", config.slot_index),
            ("idxFrame", "<u4", c.sfn_start),
        ]
    )


def _reverse_dimensions(value: Any, *, squeeze_complex: bool = True) -> np.ndarray:
    output = np.asarray(value)
    if (
        squeeze_complex
        and np.iscomplexobj(output)
        and output.ndim == 3
        and output.shape[-1] == 1
    ):
        output = output[:, :, 0]
    return (
        output.transpose(tuple(reversed(range(output.ndim))))
        if output.ndim > 1
        else output
    )


def _records(rows: list[list[tuple[str, Any, Any]]]) -> np.ndarray:
    if not rows:
        return np.empty((0,), dtype=[])
    dtype = np.dtype([(name, spec) for name, spec, _value in rows[0]])
    output = np.zeros((len(rows),), dtype=dtype)
    for index, row in enumerate(rows):
        for name, _spec, value in row:
            output[name][index] = value
    return output


def _round_cast(values: Any, dtype: Any) -> np.ndarray:
    source = np.asarray(values)
    rounded = np.where(
        np.isfinite(source), np.sign(source) * np.floor(np.abs(source) + 0.5), 0
    )
    return np.clip(rounded, np.iinfo(dtype).min, np.iinfo(dtype).max).astype(dtype)


def write_srs_ue_cuphy(path: Path | str, result: SrsCaseResult, index: int) -> Path:
    return write_srs_ue_transmit(
        path=path, config=result.config, tx=result.transmitters[index], index=index
    )


def write_srs_ue_transmit(
    path: Path | str, config: SrsCaseConfig, tx: Any, index: int
) -> Path:
    """Serialize one SRS TX product in genSrs.m saveTV_srs order."""

    output = prepare_artifact_path(path)
    grid = tx.grid.detach().cpu().numpy().transpose(2, 1, 0)
    with create_h5_file(output) as h5:
        # SRS parameters followed by the compact FP16 transmit grid.
        h5.create_dataset("SrsParams", data=_srs_params(config, index))
        h5.create_dataset("X_tf_fp16", data=_complex16(grid))
    return output


def _host(value: Any) -> np.ndarray:
    return (
        value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)
    )


def write_srs_gnb_cuphy(
    path: Path | str,
    result: SrsCaseResult,
    artifact_outputs: tuple[object, ...] | None = None,
) -> Path:
    """Write SRS detector inputs and references in detSrs.m save order."""

    output = prepare_artifact_path(path)
    config = result.config
    table = derive_srs_receiver_tables()
    parameters = result.cuphy_parameters
    cell = result.cuphy_cell_parameters
    ue_rows = []
    for prm in parameters:
        mapping = sum(
            int(prm.srsAntPortToUeAntMap[port]) * 2 ** (8 * port)
            for port in range(prm.nAntPorts)
        )
        ue_rows.append(
            [
                ("nAntPorts", "u1", prm.nAntPorts),
                ("nSyms", "u1", prm.nSyms),
                ("nRepetitions", "u1", prm.nRepetitions),
                ("combSize", "u1", prm.combSize),
                ("startSym", "u1", prm.startSym),
                ("sequenceId", "<u2", prm.sequenceId),
                ("configIdx", "u1", prm.configIdx),
                ("bandwidthIdx", "u1", prm.bandwidthIdx),
                ("combOffset", "u1", prm.combOffset),
                ("cyclicShift", "u1", prm.cyclicShift),
                ("frequencyPosition", "u1", prm.frequencyPosition),
                ("frequencyShift", "<u2", prm.frequencyShift),
                ("frequencyHopping", "u1", prm.frequencyHopping),
                ("resourceType", "u1", prm.resourceType),
                ("Tsrs", "<u2", prm.Tsrs),
                ("Toffset", "<u2", prm.Toffset),
                ("groupOrSequenceHopping", "u1", prm.groupOrSequenceHopping),
                ("prgSize", "<u2", prm.prgSizeL2),
                ("RNTI", "<u2", prm.RNTI),
                ("srsAntPortToUeAntMap", "<u4", mapping),
            ]
        )
    cell_record = _compound(
        [
            ("slotNum", "<u2", cell.slotNum),
            ("frameNum", "<u2", cell.frameNum),
            ("mu", "u1", cell.mu),
            ("nRxAntSrs", "<u2", cell.nRxAntSrs),
            ("nRxAnt", "<u2", cell.nRxAntSrs),
            ("srsStartSym", "u1", cell.srsStartSym),
            ("nPrbs", "<u2", cell.nPrbs),
            ("nSrsSym", "u1", cell.nSrsSym),
            ("nSrsUes", "<u2", len(parameters)),
            ("chEstAlgoIdx", "u1", config.algorithm.estimator),
            ("chEstToL2NormalizationAlgo", "u1", config.algorithm.normalization),
            ("chEstToL2ConstantScaler", "<f4", config.algorithm.constant_scaler),
        ]
    )
    with create_h5_file(output) as h5:
        # Detector input and static/dynamic SRS parameters.
        h5.create_dataset(
            "DataRx",
            data=_complex16(
                _reverse_dimensions(result.cuphy_detector_input.detach().cpu().numpy())
            ),
        )
        h5.create_dataset("srsUePrms", data=_records(ue_rows))
        h5.create_dataset("srsCellParams", data=cell_record)

        # Per-UE SNR, channel-estimate, L2, quantized, and wideband references.
        wide_rows = []
        l2_rows = []
        buffer_rows = []
        for i, value in enumerate(
            result.cuphy_outputs if artifact_outputs is None else artifact_outputs
        ):
            out = {
                name: (
                    _host(getattr(value, name))
                    if hasattr(getattr(value, name), "detach")
                    else getattr(value, name)
                )
                for name in (
                    "rbSnrs",
                    "Hest",
                    "HestToL2",
                    "HestNormToL2",
                    "widebandNoiseEnergy",
                    "widebandSignalEnergy",
                    "widebandSnr",
                    "toEstMicroSec",
                    "widebandCsCorrUse",
                    "widebandCsCorrNotUse",
                    "widebandCsCorrRatioDb",
                    "startValidPrg",
                    "nPrbGrps",
                    "nPrbGrpsL2",
                    "prgSizeL2",
                    "chEstBuffer_nRxAntSrs",
                    "chEstBuffer_nPrbGrps",
                    "chEstBuffer_nUeAnt",
                    "chEstBuffer_startPrbGrp",
                )
            }
            h5.create_dataset(
                f"rbSnrsUe{i}",
                data=_reverse_dimensions(
                    np.asarray(out["rbSnrs"], dtype=np.float32).reshape(-1, 1),
                    squeeze_complex=False,
                ),
            )
            hest_source = np.asarray(out["Hest"])
            hest = np.asarray(hest_source, dtype=np.complex64)
            h5.create_dataset(f"HestUe{i}", data=_complex32(_reverse_dimensions(hest)))
            normalized = np.asarray(out["HestNormToL2"])
            normalized = np.where(np.isfinite(normalized), normalized, 0)
            normalized = _reverse_dimensions(normalized)
            packed = np.empty(normalized.shape, dtype=[("re", "<i2"), ("im", "<i2")])
            packed["re"] = _round_cast(normalized.real, np.int16)
            packed["im"] = _round_cast(normalized.imag, np.int16)
            h5.create_dataset(f"HestNormToL2Ue{i}", data=packed)

            maximum = np.max(np.abs(hest_source))
            scaled = hest_source / maximum if maximum else hest_source
            scaled = _reverse_dimensions(scaled)
            h5.create_dataset(
                f"Hest_32bitR_Ue{i}",
                data=_round_cast(scaled.real * 32768, np.int16),
            )
            h5.create_dataset(
                f"Hest_32bitI_Ue{i}",
                data=_round_cast(scaled.imag * 32768, np.int16),
            )
            scalar = lambda name: np.asarray(out[name]).item()
            wide_rows.append(
                [
                    ("widebandNoiseEnergy", "<f4", scalar("widebandNoiseEnergy")),
                    ("widebandSignalEnergy", "<f4", scalar("widebandSignalEnergy")),
                    ("widebandSnr", "<f4", scalar("widebandSnr")),
                    ("toEstMicroSec", "<f4", scalar("toEstMicroSec")),
                    ("widebandCsCorrUse", "<f4", scalar("widebandCsCorrUse")),
                    ("widebandCsCorrNotUse", "<f4", scalar("widebandCsCorrNotUse")),
                    ("widebandCsCorrRatioDb", "<f4", scalar("widebandCsCorrRatioDb")),
                    ("startValidPrg", "<u2", out["startValidPrg"]),
                    ("nValidPrg", "<u2", out["nPrbGrps"]),
                ]
            )
            # detSrs_alt.m writes these uncast, so MATLAB stores them as double.
            l2_rows.append(
                [
                    ("nPrbGrps", "<f8", out["nPrbGrpsL2"]),
                    ("prgSize", "<f8", out["prgSizeL2"]),
                ]
            )
            buffer_rows.append(
                [
                    ("nRxAnt", "<u2", out["chEstBuffer_nRxAntSrs"]),
                    ("nPrbGrps", "<u2", out["chEstBuffer_nPrbGrps"]),
                    ("nUeAnt", "u1", out["chEstBuffer_nUeAnt"]),
                    ("startPrbGrp", "<u2", out["chEstBuffer_startPrbGrp"]),
                ]
            )
        h5.create_dataset("srsChEstToL2Prms", data=_records(l2_rows))
        h5.create_dataset("widebandSrsStats", data=_records(wide_rows))
        h5.create_dataset("srsChEstBufferInfo", data=_records(buffer_rows))

        # Frequency-occurrence, interpolation, debias, and RKHS tables.
        complex_names = (
            "srsFocc",
            "srsFocc_comb2",
            "srsFocc_comb4",
            "W_comb2_nPorts1_wide",
            "W_comb2_nPorts2_wide",
            "W_comb2_nPorts4_wide",
            "W_comb2_nPorts8_wide",
            "W_comb4_nPorts1_wide",
            "W_comb4_nPorts2_wide",
            "W_comb4_nPorts4_wide",
            "W_comb4_nPorts6_wide",
            "W_comb4_nPorts12_wide",
            "W_comb2_nPorts1_narrow",
            "W_comb2_nPorts2_narrow",
            "W_comb2_nPorts4_narrow",
            "W_comb2_nPorts8_narrow",
            "W_comb4_nPorts1_narrow",
            "W_comb4_nPorts2_narrow",
            "W_comb4_nPorts4_narrow",
            "W_comb4_nPorts6_narrow",
            "W_comb4_nPorts12_narrow",
        )
        for name in complex_names:
            values = np.asarray(getattr(table, name))
            quantized = fp16nv(values.real) + 1j * fp16nv(values.imag)
            h5.create_dataset(
                name.replace("srsFocc", "focc_table"),
                data=_complex32(_reverse_dimensions(quantized.astype(np.complex64))),
            )
        debias_names = (
            "noisEstDebias_comb2_nPorts1",
            "noisEstDebias_comb2_nPorts2",
            "noisEstDebias_comb2_nPorts4",
            "noisEstDebias_comb2_nPorts8",
            "noisEstDebias_comb4_nPorts1",
            "noisEstDebias_comb4_nPorts2",
            "noisEstDebias_comb4_nPorts4",
            "noisEstDebias_comb4_nPorts6",
            "noisEstDebias_comb4_nPorts12",
        )
        h5.create_dataset(
            "debiasPrms",
            data=_compound(
                [
                    (name, "<f4", np.real_if_close(getattr(table, name)))
                    for name in debias_names
                ]
            ),
        )
        rkhs = table.srs_rkhs_tables
        h5.create_dataset(
            "srsRkhsPrms",
            data=_compound([("nGrids", "u1", rkhs.rkhsPrms.nGridSizes)]),
        )
        grid_rows = []
        for index, grid in enumerate(rkhs.gridPrms):
            grid_rows.append(
                [
                    ("nEigs", "u1", grid.nEig),
                    ("gridSize", "<u2", grid.gridSize),
                    ("zpGridSize", "<u2", grid.zpGridSize),
                ]
            )
            h5.create_dataset(
                f"srsRkhs_eigenVecs_grid{index}",
                data=_reverse_dimensions(
                    fp16nv(np.real(rkhs.eigenVecTable[index])), squeeze_complex=False
                ).astype("<f2"),
            )
            h5.create_dataset(
                f"srsRkhs_eigValues_grid{index}",
                data=_reverse_dimensions(
                    fp16nv(np.real(rkhs.eigValTable[index])).reshape(-1, 1),
                    squeeze_complex=False,
                ).astype("<f2"),
            )
            h5.create_dataset(
                f"srsRkhs_eigenCorr_grid{index}",
                data=_complex16(
                    _reverse_dimensions(project_srs_corr_for_artifact(rkhs, index))
                ),
            )
            h5.create_dataset(
                f"srsRkhs_secondStageTwiddleFactors_grid{index}",
                data=_complex16(
                    _reverse_dimensions(
                        np.asarray(
                            rkhs.secondStageTwiddleFactorsTableFp16[index], np.complex64
                        )
                    )
                ),
            )
            h5.create_dataset(
                f"srsRkhs_secondStageFourierPerm_grid{index}",
                data=_reverse_dimensions(
                    np.asarray(rkhs.secondStageFourierPermTable[index], np.uint8),
                    squeeze_complex=False,
                ),
            )
        h5.create_dataset("rkhsGridPrms", data=_records(grid_rows))
    return output


def _matlab_round(value: float) -> int:
    if not np.isfinite(value):
        return 0
    return int(np.floor(value + 0.5)) if value >= 0 else int(np.ceil(value - 0.5))


def write_srs_fapi(
    path: Path | str,
    result: SrsCaseResult,
    artifact_outputs: tuple[object, ...] | None = None,
    *,
    physical_fronthaul: bool = False,
) -> Path:
    """Write SRS FAPI data in saveTV_FAPI.m section order."""

    output = prepare_artifact_path(path)
    config = result.config
    carrier = config.carrier
    detector = result.detector_input.detach().cpu().numpy()
    raw = result.raw_receive.detach().cpu().numpy()
    n_ports = (
        detector.shape[-1]
        if physical_fronthaul
        else (
            carrier.uplink_fronthaul_ports
            if config.dynamic_beamforming
            else carrier.gnb_antennas
        )
    )
    _unused_regular = detector[:, :, :n_ports]
    regular_raw = raw[:, :, :n_ports]
    srs_grid = detector
    srs_raw = raw
    regular_compressed, _ = oran_compress(
        regular_raw, 1, maximum_resource_elements=carrier.subcarriers
    )
    srs_compressed, _ = oran_compress(
        srs_raw, 1, maximum_resource_elements=carrier.subcarriers
    )
    prach = (
        None
        if config.time_domain_simulation
        else result.raw_prach_receive.detach().cpu().numpy()
    )
    prach_compressed = (
        None
        if prach is None
        else oran_compress(prach, 1, maximum_resource_elements=carrier.subcarriers)[0]
    )
    bandwidth = int(
        np.ceil(
            carrier.grid_resource_blocks * 12 * carrier.subcarrier_spacing_hz / 1e6 / 5
        )
        * 5
    )
    dynamic = int(config.dynamic_beamforming)
    num_ant = carrier.gnb_srs_antennas if dynamic else carrier.gnb_antennas
    num_tx_port = carrier.downlink_fronthaul_ports if dynamic else carrier.gnb_antennas
    num_rx_port = carrier.uplink_fronthaul_ports if dynamic else carrier.gnb_antennas
    with create_h5_file(output) as h5:
        # Global and cell configuration.
        h5.create_dataset("SFN", data=np.asarray([[carrier.sfn_start]], dtype="<u4"))
        h5.create_dataset(
            "BFPforCuphy",
            data=np.asarray([[config.bfp_width]], dtype="<u4"),
        )
        h5.create_dataset("FixedPointforCuphy", data=np.zeros((1, 1), dtype="<u4"))
        h5.create_dataset("fhMsgMode", data=np.zeros((1, 1), dtype="<u4"))
        h5.create_dataset(
            "Cell_Config",
            data=_compound(
                [
                    ("dlGridSize", "<u4", carrier.grid_resource_blocks),
                    ("ulGridSize", "<u4", carrier.grid_resource_blocks),
                    ("dlBandwidth", "<u4", bandwidth),
                    ("ulBandwidth", "<u4", bandwidth),
                    ("numTxAnt", "<u4", num_ant),
                    ("numRxAnt", "<u4", num_ant),
                    ("numRxAntSrs", "<u4", carrier.gnb_srs_antennas),
                    ("numTxPort", "<u4", num_tx_port),
                    ("numRxPort", "<u4", num_rx_port),
                    ("mu", "<u4", carrier.numerology),
                    ("phyCellId", "<u4", carrier.cell_identity),
                    ("dmrsTypeAPos", "<u4", 2),
                    ("FrameDuplexType", "<u4", 1),
                    ("enable_fapiv3_csi2_api", "<u4", 0),
                    ("ul_gain_calibration", "<f8", 48.68),
                    ("enable_codebook_BF", "<u4", 1),
                    ("max_amp_ul", "<f8", 65504.0),
                    ("enable_dynamic_BF", "<u4", dynamic),
                    ("enable_static_dynamic_beamforming", "<u4", 0),
                    ("negTV_enable", "<u4", 0),
                    ("pusch_seg0_Tchan_start_offset", "<f8", 1000.0),
                    ("pusch_seg0_Tchan_duration", "<f8", 4500.0),
                    ("pusch_seg1_Tchan_start_offset", "<f8", 1000.0),
                    ("pusch_seg1_Tchan_duration", "<f8", 2000.0),
                ]
            ),
        )
        # PRACH defaults and shared precoding/algorithm/CSI-map tables.
        h5.create_dataset(
            "Prach_Config",
            data=_compound(
                [
                    ("prachSequenceLength", "<u4", 1),
                    ("prachSubCSpacing", "<u4", carrier.numerology),
                    ("restrictedSetConfig", "<u4", 0),
                    ("numPrachFdOccasions", "<u4", 1),
                    ("prachConfigIndex", "<u4", 158),
                    ("SsbPerRach", "<u4", 0),
                    ("prachMultipleCarriersInABand", "<u4", 0),
                ]
            ),
        )
        h5.create_dataset("n_RO_Config", data=np.ones((1, 1), dtype="<u4"))
        h5.create_dataset(
            "RO_Config_1",
            data=_compound(
                [
                    ("prachRootSequenceIndex", "<u4", 0),
                    ("numRootSequences", "<u4", 64),
                    ("k1", "<u4", 0),
                    ("prachZeroCorrConf", "<u4", 10),
                    ("numUnusedRootSequences", "<u4", 0),
                ]
            ),
        )
        _write_precoding_matrices(h5)
        _write_alg_config(
            h5,
            srs_estimator=config.algorithm.estimator,
            srs_normalization=config.algorithm.normalization,
            srs_constant_scaler=int(config.algorithm.constant_scaler),
        )
        _write_csi_maps(h5)
        h5.create_dataset(
            "enable_static_dynamic_beamforming",
            data=np.zeros((1, 1), dtype="<f8"),
        )
        h5.create_dataset("nPdu", data=np.asarray([[config.ue_count]], dtype="<u4"))
        # Per-PDU parameters and SRS indication reports.
        for index, (pdu, detected) in enumerate(
            zip(
                config.pdus[: config.ue_count],
                result.cuphy_outputs if artifact_outputs is None else artifact_outputs,
                strict=True,
            ),
            1,
        ):
            m_srs = int(
                SRS_BANDWIDTH_TABLE[pdu.configuration_index][2 * pdu.bandwidth_index]
            )
            num_prgs = m_srs // pdu.prg_size
            beam_spec = (
                "<u4"
                if len(pdu.beam_indices) == 1
                else ("<u4", (len(pdu.beam_indices),))
            )
            beam_value = (
                pdu.beam_indices[0] if len(pdu.beam_indices) == 1 else pdu.beam_indices
            )
            antenna_mask = (1 << pdu.antenna_ports) - 1
            h5.create_dataset(
                f"PDU{index}",
                data=_compound(
                    [
                        ("type", "<u4", 9),
                        ("RNTI", "<u4", pdu.rnti),
                        ("BWPSize", "<u4", pdu.bwp_size),
                        ("BWPStart", "<u4", pdu.bwp_start),
                        ("numAntPorts", "<u4", int(np.log2(pdu.antenna_ports))),
                        ("numSymbols", "<u4", int(np.log2(pdu.symbols))),
                        ("numRepetitions", "<u4", int(np.log2(pdu.repetitions))),
                        ("combSize", "<u4", int(np.log2(pdu.comb_size)) - 1),
                        ("timeStartPosition", "<u4", pdu.start_symbol),
                        ("configIndex", "<u4", pdu.configuration_index),
                        ("sequenceId", "<u4", pdu.sequence_id),
                        ("bandwidthIndex", "<u4", pdu.bandwidth_index),
                        ("combOffset", "<u4", pdu.comb_offset),
                        ("cyclicShift", "<u4", pdu.cyclic_shift),
                        ("frequencyPosition", "<u4", pdu.frequency_position),
                        ("frequencyShift", "<u4", pdu.frequency_shift),
                        ("frequencyHopping", "<u4", pdu.frequency_hopping),
                        (
                            "groupOrSequenceHopping",
                            "<u4",
                            pdu.group_or_sequence_hopping,
                        ),
                        ("resourceType", "<u4", pdu.resource_type),
                        ("Tsrs", "<u4", pdu.periodicity),
                        ("Toffset", "<u4", pdu.offset),
                        ("Beamforming", "<u4", pdu.beamforming),
                        (
                            "srsChestBufferIndex",
                            "<u4",
                            max(0, pdu.estimate_buffer_index),
                        ),
                        ("prgSize", "<u4", pdu.prg_size),
                        ("numPRGs", "<u4", num_prgs),
                        ("digBFInterfaces", "<u4", pdu.digital_bf_interfaces),
                        ("beamIdx", beam_spec, beam_value),
                        ("numTotalUeAntennas", "<u4", pdu.antenna_ports),
                        ("ueAntennasInThisSrsResourceSet", "<u4", antenna_mask),
                        ("sampledUeAntennas", "<u4", antenna_mask),
                        ("usage", "<u4", pdu.usage),
                        ("srsPduIdx", "<u4", index),
                        ("lastSrsPdu", "<u4", int(index == config.ue_count)),
                        ("idxInd", "<f8", float(index)),
                        ("nInd", "<f8", 1.0),
                    ]
                ),
            )
            scalar = lambda name: float(
                np.asarray(_host(getattr(detected, name))).item()
            )
            timing = scalar("toEstMicroSec")
            timing = 0.0 if np.isnan(timing) else timing
            wide = min(255, max(0, _matlab_round(2 * scalar("widebandSnr") + 128)))
            tc = 1 / (480e3 * 4096)
            h5.create_dataset(
                f"IND{index}report0",
                data=_compound(
                    [
                        (
                            "TimingAdvance",
                            "<u4",
                            _matlab_round(
                                timing * 1e-6 / (16 * 64 * tc / 2**carrier.numerology)
                            )
                            + 31,
                        ),
                        (
                            "TimingAdvanceNano",
                            "<i2",
                            min(16800, max(-16800, _matlab_round(1000 * timing))),
                        ),
                        ("wideBandSNR", "u1", wide),
                        ("prgSize", "<u2", 1),
                        ("numSymbols", "u1", pdu.symbols),
                        ("numReportedSymbols", "u1", 1),
                        ("numPRGs", "<u2", detected.nUniqueHops * detected.nPrbsPerHop),
                    ]
                ),
            )
            h5.create_dataset(
                f"IND{index}report1",
                data=_compound(
                    [
                        ("numUeSrsAntPorts", "<u2", pdu.antenna_ports),
                        (
                            "numGnbAntennaElements",
                            "<u2",
                            detected.chEstBuffer_nRxAntSrs,
                        ),
                        ("prgSize", "<u2", detected.prgSizeL2),
                        (
                            "numPRGs",
                            "<u2",
                            detected.nUniqueHops
                            * detected.nPrbsPerHop
                            // detected.prgSizeL2,
                        ),
                    ]
                ),
            )
            rb = _host(detected.rbSnrs)[: detected.nUniqueHops * detected.nPrbsPerHop]
            rb = np.asarray(
                [
                    min(255, max(0, _matlab_round(2 * float(value) + 128)))
                    for value in rb
                ],
                dtype=np.uint8,
            ).reshape(-1, 1)
            h5.create_dataset(
                f"IND{index}_rbSNR", data=_reverse_dimensions(rb, squeeze_complex=False)
            )
            hest = _host(detected.Hest)
            _unused_to_l2 = _host(detected.HestToL2)
            normalized = _host(detected.HestNormToL2)
            normalized_int = _round_cast(normalized.real, np.int16) + 1j * _round_cast(
                normalized.imag, np.int16
            )
            h5.create_dataset(
                f"IND{index}_Hest",
                data=_complex32(_reverse_dimensions(hest.astype(np.complex64))),
            )
            h5.create_dataset(
                f"IND{index}_HestNormToL2",
                data=_complex32(
                    _reverse_dimensions(normalized_int.astype(np.complex64))
                ),
            )
        # Optional PRACH grid carried beside SRS.
        if prach is not None:
            assert prach_compressed is not None
            prach_fp16 = fp16nv(prach.real) + 1j * fp16nv(prach.imag)
            h5.create_dataset("nPrach", data=np.ones((1, 1), dtype="<u4"))
            h5.create_dataset(
                "X_tf_prach_1_fp16",
                data=_complex16(_reverse_dimensions(prach_fp16.astype(np.complex64))),
            )
            h5.create_dataset("X_tf_prach_1_cSamples_bfp14", data=prach_compressed[0].T)
            h5.create_dataset("X_tf_prach_1_cSamples_bfp9", data=prach_compressed[1].T)
            h5.create_dataset("X_tf_prach_1_fx", data=oran_fixed_point(prach))
        # SRS-specific grid representations and empty fronthaul messages.
        h5.create_dataset(
            "X_tf_srs_fp16",
            data=_complex16(_reverse_dimensions(srs_grid.astype(np.complex64))),
        )
        h5.create_dataset("X_tf_srs_cSamples_bfp14", data=srs_compressed[0].T)
        h5.create_dataset("X_tf_srs_cSamples_bfp9", data=srs_compressed[1].T)
        h5.create_dataset("X_tf_srs_fx", data=oran_fixed_point(srs_grid))
        h5.create_dataset("nMsg", data=np.zeros((1, 1), dtype="<u4"))
        h5.create_dataset("nMsg_new", data=np.zeros((1, 1), dtype="<u4"))
    return output


__all__ = [
    "srs_config_document",
    "write_srs_config_yaml",
    "write_srs_fapi",
    "write_srs_gnb_cuphy",
    "write_srs_ue_cuphy",
    "write_srs_ue_transmit",
]
