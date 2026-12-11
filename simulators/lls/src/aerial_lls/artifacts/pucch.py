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

"""LLS PUCCH YAML, UE/gNB cuPHY, and FAPI TV writers."""

from __future__ import annotations

import math
from copy import deepcopy
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch

from aerial_lls.artifacts.serialization.hdf5_write_nv import complex16 as _complex16
from aerial_lls.artifacts.serialization.hdf5_write_nv import complex32 as _complex32
from aerial_lls.artifacts.serialization.hdf5_write_nv import (
    compound_record as _compound,
)
from aerial_lls.artifacts.serialization.hdf5_write_nv import (
    create_h5_file,
    prepare_artifact_path,
)
from aerial_lls.fec.uci.polar import derive_polar_uci_parameters
from aerial_lls.fronthaul.compression import fp16nv, oran_compress, oran_fixed_point
from aerial_lls.pucch import PucchCaseConfig, PucchCaseResult
from aerial_lls.runtime import ThreefryStream

from .config_yaml import write_config_document
from .prach import _write_alg_config, _write_csi_maps, _write_precoding_matrices

PucchArtifactHostCache = dict[int, np.ndarray]


def _host(
    value: Any,
    cache: PucchArtifactHostCache | None = None,
) -> np.ndarray:
    if not isinstance(value, torch.Tensor):
        return np.asarray(value)
    if cache is not None:
        cached = cache.get(id(value))
        if cached is not None:
            return cached
    host = value.detach().cpu().numpy()
    if cache is not None:
        cache[id(value)] = host
    return host


def _scalar(value: Any, cache: PucchArtifactHostCache | None = None) -> Any:
    return _host(value, cache).item()


def _pucch_artifact_tensors(
    result: PucchCaseResult,
) -> list[torch.Tensor]:
    """Gather artifact tensor references in detector order, including aliases."""

    tensors: list[torch.Tensor] = [result.detector_input, result.raw_receive]
    if result.raw_prach_receive is not None:
        tensors.append(result.raw_prach_receive)
    for detection in result.detections:
        tensors.extend(
            (
                detection.sequence1,
                detection.sequence2,
                detection.dtx,
                detection.crc_error1,
                detection.crc_error2,
                detection.sinr_db,
                detection.rsrp_db,
                detection.rssi_db,
                detection.interference_db,
                detection.timing_microseconds,
                detection.front_end_llrs,
                detection.segment1_llrs,
                detection.segment2_llrs,
            )
        )
        if detection.confidence is not None:
            tensors.append(detection.confidence)
        if detection.sr_indication is not None:
            tensors.append(detection.sr_indication)
    return tensors


def _cache_pucch_tensor_group(
    values: list[torch.Tensor],
    cache: PucchArtifactHostCache,
) -> None:
    """Batch one device/dtype group's host transfer into the identity cache."""

    sizes = [value.numel() for value in values]
    if not any(sizes):
        for value in values:
            cache[id(value)] = np.empty(
                tuple(value.shape), dtype=value.detach().cpu().numpy().dtype
            )
        return
    combined = torch.cat(
        [value.detach().reshape(-1) for value in values if value.numel()]
    )
    host = combined.cpu().numpy()
    offset = 0
    for value, size in zip(values, sizes, strict=True):
        if size:
            cache[id(value)] = host[offset : offset + size].reshape(tuple(value.shape))
            offset += size
        else:
            cache[id(value)] = np.empty(tuple(value.shape), dtype=host.dtype)


def materialize_pucch_artifact_host(
    result: PucchCaseResult,
) -> PucchArtifactHostCache:
    """Transfer all PUCCH artifact tensors once, grouped by device/dtype."""

    tensors = _pucch_artifact_tensors(result)
    unique: dict[int, torch.Tensor] = {}
    for value in tensors:
        unique.setdefault(id(value), value)
    groups: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = {}
    for value in unique.values():
        groups.setdefault((value.device, value.dtype), []).append(value)
    cache: PucchArtifactHostCache = {}
    for values in groups.values():
        _cache_pucch_tensor_group(values, cache)
    return cache


def _matrix(value: Any, dtype: Any) -> np.ndarray:
    return np.asarray(value, dtype=dtype).reshape(-1, 1)


def pucch_config_document(config: PucchCaseConfig) -> dict[str, Any]:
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
            "pucch": config.ue_count,
            "pusch": 0,
            "srs": 0,
            "bfw": 0,
        }
    )
    carrier = document["carrier"]
    carrier.update(
        {
            "carrierFreq": config.carrier.carrier_frequency_ghz,
            "duplex": config.carrier.duplex,
            "mu": config.carrier.numerology,
            "N_grid_start_mu": config.carrier.grid_start,
            "N_grid_size_mu": config.carrier.grid_resource_blocks,
            "N_ID_CELL": config.carrier.cell_identity,
            "Nant_gNB": config.carrier.gnb_antennas,
            "Nant_UE": config.carrier.ue_antennas,
            "N_FhPort_DL": config.carrier.gnb_antennas,
            "N_FhPort_UL": config.carrier.gnb_antennas,
        }
    )
    initialization = ThreefryStream(config.case_id, device="cpu")
    document["ssb"]["mib"] = initialization.payload_bits(24).tolist()
    document["pdcch"][0]["DCI"][0]["Payload"] = initialization.payload_bits(45).tolist()
    prototype = document["pucch"][0]
    document["pucch"] = []
    for pdu in config.pdus:
        value = deepcopy(prototype)
        value.update(
            {
                "BWPSize": pdu.bwp_size,
                "BWPStart": pdu.bwp_start,
                "RNTI": pdu.rnti,
                "FormatType": pdu.format_type,
                "multiSlotTxIndicator": pdu.multi_slot_tx_indicator,
                "pi2Bpsk": pdu.pi2_bpsk,
                "maxCodeRate": pdu.max_code_rate,
                "prbStart": pdu.prb_start,
                "prbSize": pdu.prb_size,
                "startSym": pdu.start_symbol,
                "nSym": pdu.symbol_count,
                "freqHopFlag": pdu.frequency_hopping,
                "secondHopPRB": pdu.second_hop_prb,
                "groupHopFlag": pdu.group_hopping,
                "sequenceHopFlag": pdu.sequence_hopping,
                "hoppingId": pdu.hopping_id,
                "cs0": pdu.initial_cyclic_shift,
                "dataScramblingId": pdu.data_scrambling_id,
                "tOCCidx": pdu.time_domain_occ_index,
                "PreDftOccIdx": pdu.pre_dft_occ_index,
                "PreDftOccLen": pdu.pre_dft_occ_length,
                "AddDmrsFlag": pdu.additional_dmrs,
                "DmrsScramblingId": pdu.dmrs_scrambling_id,
                "DMRScyclicshift": pdu.dmrs_cyclic_shift,
                "digBFInterfaces": pdu.digital_bf_interfaces,
                "beamIdx": list(pdu.beam_indices),
                "SRFlag": pdu.sr_flag,
                "BitLenHarq": pdu.harq_bits,
                "BitLenSr": pdu.sr_bits,
                "BitLenCsiPart1": pdu.csi_part1_bits,
                "positiveSR": pdu.positive_sr,
                "DTX": pdu.dtx,
                "idxUE": pdu.ue_index,
                "DTXthreshold": pdu.dtx_threshold,
                "rank": pdu.rank,
                "rankBitOffset": pdu.rank_bit_offset,
                "rankBitSize": pdu.rank_bit_size,
                "UciP1ToP2Crpd": {"numPart2s": pdu.csi_part2_reports},
            }
        )
        document["pucch"].append(value)
    channel = deepcopy(document["Chan"][0])
    document["Chan"] = []
    for item in config.channels:
        value = deepcopy(channel)
        value.update(
            {
                "type": item.channel_type,
                "SNR": item.snr_db,
                "delay": item.delay_seconds,
                "CFO": item.cfo_hz,
                "gain": item.gain,
            }
        )
        document["Chan"].append(value)
    control = document["SimCtrl"]
    control.update(
        {
            "N_UE": config.ue_count,
            "N_frame": 1,
            "N_slot_run": 1,
            "timeDomainSim": int(config.time_domain_simulation),
            "force_pucch_payload_as": config.force_payload,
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
            "TdiModePf3": config.algorithm.tdi_mode_format3,
            "dtxModePf2": int(config.algorithm.dtx_mode_format2),
            "useNrUCIDecode": int(config.algorithm.use_nr_uci_decode),
            "listLength": config.algorithm.list_length,
        }
    )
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
    document["prach"][0]["configurationIndex"] = config.prach_configuration_index
    control["genTV"].update(
        {
            "enable": 1,
            "enableUE": 1,
            "genYamlCfg": 0,
            "TVname": f"TVnr_{config.case_id:04d}",
            "slotIdx": config.slot_index,
            "forceSlotIdxFlag": 1,
        }
    )
    control["oranComp"]["Nre_max"] = config.carrier.subcarriers
    return document


def write_pucch_config_yaml(path: Path | str, config: PucchCaseConfig) -> Path:
    return write_config_document(path, pucch_config_document(config))


def write_pucch_ue_cuphy(path: Path | str, result: PucchCaseResult, index: int) -> Path:
    return write_pucch_ue_transmit(path, result.config, result.transmitters[index])


def write_pucch_ue_transmit(path: Path | str, config: PucchCaseConfig, tx: Any) -> Path:
    """Serialize one native PUCCH TX product without a full case result."""
    output = prepare_artifact_path(path)
    p = tx.pdu
    c = config.carrier
    parameters = _compound(
        [
            ("BWPStart", "<u4", p.bwp_start),
            ("tOCCidx", "<u4", p.time_domain_occ_index),
            ("startSym", "<u4", p.start_symbol),
            ("prbIdx", "<u4", p.prb_start),
            ("formatType", "<u4", p.format_type),
            ("nPRBs", "<u4", p.prb_size),
            ("nRNTI", "<u4", p.rnti),
            ("nID", "<u4", p.data_scrambling_id),
            ("nSym", "<u4", p.symbol_count),
            ("slotNumber", "<u4", config.slot_index % c.slots_per_frame),
            ("Nsymbols_per_slot", "<u4", 14),
            ("IntraSlotfreqHop", "<u4", p.frequency_hopping),
            ("GroupHopping", "<u4", p.group_hopping),
            ("sequenceHopFlag", "<u4", p.sequence_hopping),
            ("hop_id", "<u4", p.hopping_id),
            ("prbStart", "<u4", p.prb_start),
            ("dataScramblingId", "<u4", p.data_scrambling_id),
            ("secondHopPRB", "<u4", p.second_hop_prb),
            ("cs0", "<u4", p.initial_cyclic_shift),
        ]
    )
    # LLS's HDF5 helper reverses MATLAB's (subcarrier, symbol, antenna)
    # dimensions at the serialization boundary.
    grid = tx.grid.detach().cpu().numpy().transpose(2, 1, 0)
    with create_h5_file(output) as artifact:
        # PUCCH parameters followed by the frequency-domain transmit grid.
        artifact.create_dataset("PucchParams", data=parameters)
        artifact.create_dataset(
            "X_tf",
            data=(
                np.zeros(grid.shape, dtype=np.float32)
                if not np.any(grid)
                else _complex32(grid)
            ),
        )
    return output


def _record_array(records: list[np.ndarray]) -> np.ndarray:
    # MATLAB writes an absent format as [], whose class is double.
    return np.concatenate(records) if records else np.empty((0, 0), dtype=np.float64)


def _pucch_parameter(pdu: Any, output_index: int) -> np.ndarray:
    common = [
        ("BWPStart", "<u2", pdu.bwp_start),
        ("uciOutputIdx", "<u2", output_index),
        ("formatType", "u1", pdu.format_type),
        ("rnti", "<u2", pdu.rnti),
    ]
    if pdu.format_type in (0, 1):
        common.extend(
            [
                ("multiSlotTxIndicator", "u1", pdu.multi_slot_tx_indicator),
                ("pi2Bpsk", "u1", pdu.pi2_bpsk),
            ]
        )
    common.extend(
        [
            ("startPrb", "<u2", pdu.prb_start),
            ("startSym", "u1", pdu.start_symbol),
            ("nSym", "u1", pdu.symbol_count),
            ("secondHopPrb", "<u2", pdu.second_hop_prb),
            ("freqHopFlag", "u1", pdu.frequency_hopping),
            ("bitLenHarq", "<u2", pdu.harq_bits),
        ]
    )
    if pdu.format_type in (0, 1):
        common.extend(
            [
                ("groupHopFlag", "u1", pdu.group_hopping),
                ("sequenceHopFlag", "u1", pdu.sequence_hopping),
                ("initialCyclicShift", "<u2", pdu.initial_cyclic_shift),
                ("timeDomainOccIdx", "u1", pdu.time_domain_occ_index),
                ("srFlag", "u1", pdu.sr_flag),
            ]
        )
    elif pdu.format_type == 2:
        common.extend(
            [
                ("prbSize", "u1", pdu.prb_size),
                ("bitLenSr", "<u2", pdu.sr_bits),
                ("bitLenCsiPart1", "<u2", pdu.csi_part1_bits),
                ("dataScramblingId", "<u2", pdu.data_scrambling_id),
                ("DmrsScramblingId", "<u2", pdu.dmrs_scrambling_id),
                ("maxCodeRate", "u1", pdu.max_code_rate),
            ]
        )
    else:
        common.extend(
            [
                ("pi2Bpsk", "u1", pdu.pi2_bpsk),
                ("prbSize", "u1", pdu.prb_size),
                ("groupHopFlag", "u1", pdu.group_hopping),
                ("sequenceHopFlag", "u1", pdu.sequence_hopping),
                ("bitLenSr", "<u2", pdu.sr_bits),
                ("bitLenCsiPart1", "<u2", pdu.csi_part1_bits),
                ("AddDmrsFlag", "u1", pdu.additional_dmrs),
                ("dataScramblingId", "<u2", pdu.data_scrambling_id),
                ("numPart2s", "<u2", pdu.csi_part2_reports),
                ("maxCodeRate", "u1", pdu.max_code_rate),
            ]
        )
    threshold = (
        -100.0
        if pdu.format_type in (0, 1) and pdu.dtx_threshold == 1
        else pdu.dtx_threshold
    )
    common.append(("DTXthreshold", "<f4", threshold))
    return _compound(common)


def _f01_output(
    detection: Any,
    cache: PucchArtifactHostCache | None = None,
) -> np.ndarray:
    bits = _host(detection.sequence1, cache)[: detection.pdu.harq_bits].astype(np.uint8)
    bits = np.pad(bits, (0, max(0, 2 - bits.size)), constant_values=0)
    pdu = detection.pdu
    confidence_value = getattr(detection, "confidence", None)
    sr_value = getattr(detection, "sr_indication", None)
    confidence = (
        int(_scalar(confidence_value, cache)) if confidence_value is not None else 0
    )
    sr = (
        int(_scalar(sr_value, cache))
        if sr_value is not None
        else int(pdu.sr_flag and pdu.positive_sr and not _scalar(detection.dtx, cache))
    )
    return _compound(
        [
            (
                "taEstMicroSec",
                "<f4",
                float(_scalar(detection.timing_microseconds, cache)),
            ),
            ("SinrDB", "<f4", float(_scalar(detection.sinr_db, cache))),
            ("InterfDB", "<f4", float(_scalar(detection.interference_db, cache))),
            ("RSSI", "<f4", float(_scalar(detection.rssi_db, cache))),
            ("RSRP", "<f4", float(_scalar(detection.rsrp_db, cache))),
            ("SRindication", "u1", sr),
            ("NumHarq", "u1", pdu.harq_bits),
            ("HarqValue0", "u1", bits[0]),
            ("HarqValue1", "u1", bits[1]),
            ("SRconfidenceLevel", "u1", confidence),
            ("HarqconfidenceLevel", "u1", confidence),
        ]
    )


def _pack_payload(values: np.ndarray, n_bits: int) -> np.ndarray:
    if not n_bits:
        return np.empty(0, dtype=np.uint8)
    byte_count = 4 * int(np.ceil(n_bits / 32))
    bits = np.pad(
        np.asarray(values, dtype=np.uint8).reshape(-1)[:n_bits],
        (0, byte_count * 8 - n_bits),
    )
    return np.packbits(bits.reshape(-1, 8), axis=1, bitorder="little").reshape(-1)


def _detection_statuses(
    pdu: Any,
    detection: Any,
    cache: PucchArtifactHostCache | None = None,
) -> tuple[int, int, int]:
    if int(_scalar(detection.dtx, cache)):
        return 3, 3, 3
    bits = pdu.harq_bits + pdu.sr_bits + pdu.csi_part1_bits
    if bits < 12:
        return 4, 4, 4
    crc = int(_scalar(detection.crc_error1, cache))
    return (1 + crc if pdu.harq_bits else 2, 1 + crc if pdu.csi_part1_bits else 2, 5)


def _f234_buffers(
    result: PucchCaseResult,
    cache: PucchArtifactHostCache | None = None,
) -> tuple[dict[str, np.ndarray], dict[int, list[np.ndarray]]]:
    payload = []
    llr = []
    seg1 = []
    seg2 = []
    dtx = []
    snr = []
    rsrp = []
    rssi = []
    interference = []
    timing = []
    harq_status = []
    csi1_status = []
    csi2_status = []
    offsets = {2: [], 3: []}
    counters = {"llr": 0, "seg1": 0, "seg2": 0, "payload": 0, "flags": 0, "stats": 0}
    for pdu, detection in zip(result.config.pdus, result.detections, strict=True):
        if pdu.format_type not in (2, 3):
            continue
        dtx.append(int(_scalar(detection.dtx, cache)))
        snr.append(float(_scalar(detection.sinr_db, cache)))
        rsrp.append(float(_scalar(detection.rsrp_db, cache)))
        rssi.append(float(_scalar(detection.rssi_db, cache)))
        interference.append(float(_scalar(detection.interference_db, cache)))
        timing.append(float(_scalar(detection.timing_microseconds, cache)))
        statuses = _detection_statuses(pdu, detection, cache)
        harq_status.append(statuses[0])
        csi1_status.append(statuses[1])
        csi2_status.append(statuses[2])
        fields = [
            ("dtxFlagOffset", "<u4", counters["flags"]),
            ("snrOffset", "<u4", counters["stats"]),
            ("RSRPoffset", "<u4", counters["stats"]),
            ("RSSIoffset", "<u4", counters["stats"]),
            ("InterfOffset", "<u4", counters["stats"]),
            ("taOffset", "<u4", counters["stats"]),
            ("harqDetStatOffset", "<u4", counters["stats"]),
            ("csiPart1DetStatOffset", "<u4", counters["stats"]),
            ("csiPart2DetStatOffset", "<u4", counters["stats"]),
        ]
        counters["flags"] += 1
        counters["stats"] += 1
        all_llr = _host(detection.front_end_llrs, cache).reshape(-1)
        fields.extend(
            [("LLRsoffset", "<u4", counters["llr"]), ("nSegLLRs", "<u4", all_llr.size)]
        )
        counters["llr"] += all_llr.size
        llr.extend(all_llr)
        if pdu.format_type == 3:
            one = _host(detection.segment1_llrs, cache).reshape(-1)
            two = _host(detection.segment2_llrs, cache).reshape(-1)
            fields.extend(
                [
                    ("Seg1LLRsoffset", "<u4", counters["seg1"]),
                    ("Seg2LLRsoffset", "<u4", counters["seg2"]),
                    ("nSeg1LLRs", "<u4", one.size),
                    ("nSeg2LLRs", "<u4", two.size),
                ]
            )
            counters["seg1"] += one.size
            counters["seg2"] += two.size
            seg1.extend(one)
            seg2.extend(two)
        sequence = _host(detection.sequence1, cache)
        cursor = 0
        mappings = [
            (
                "uciSeg1PayloadByteOffset",
                "nUciSeg1Bytes",
                sequence,
                pdu.harq_bits + pdu.sr_bits + pdu.csi_part1_bits,
            ),
            (
                "harqPayloadByteOffset",
                "nHarqBytes",
                sequence[cursor : cursor + pdu.harq_bits],
                pdu.harq_bits,
            ),
        ]
        cursor += pdu.harq_bits
        mappings.extend(
            [
                (
                    "srPayloadByteOffset",
                    "nSrBytes",
                    sequence[cursor : cursor + pdu.sr_bits],
                    pdu.sr_bits,
                ),
                (
                    "csiP1PayloadByteOffset",
                    "nCsiP1Bytes",
                    sequence[
                        cursor + pdu.sr_bits : cursor + pdu.sr_bits + pdu.csi_part1_bits
                    ],
                    pdu.csi_part1_bits,
                ),
            ]
        )
        if pdu.format_type == 3:
            mappings.append(
                (
                    "csiP2PayloadByteOffset",
                    "nCsiP2Bytes",
                    np.empty(0, dtype=np.uint8),
                    0,
                )
            )
        for offset_name, size_name, values, n_bits in mappings:
            encoded = _pack_payload(values, n_bits)
            fields.extend(
                [
                    (offset_name, "<u4", counters["payload"] if n_bits else 0),
                    (size_name, "<u4", encoded.size),
                ]
            )
            payload.extend(encoded)
            counters["payload"] += encoded.size
        if pdu.format_type == 3:
            fields.append(("BitLenCsiPart2", "<u4", 0))
        offsets[pdu.format_type].append(_compound(fields))

    def row(values: Any, dtype: Any) -> np.ndarray:
        return np.asarray(values, dtype=dtype).reshape(1, -1)

    values = {
        "pucchF234_refPayloadBuffer": row(payload, np.uint8),
        "pucchF234_refLLRbuffer": row(fp16nv(llr), np.float32),
        "pucchF234_refSeg1LLRbuffer": row(fp16nv(seg1), np.float32),
        "pucchF234_refSeg2LLRbuffer": row(fp16nv(seg2), np.float32),
        "pucchF234_refDTXbuffer": row(dtx, np.uint8),
        "pucchF234_refSnrBuffer": row(fp16nv(snr), np.float32),
        "pucchF234_refRsrpBuffer": row(fp16nv(rsrp), np.float32),
        "pucchF234_refRssiBuffer": row(fp16nv(rssi), np.float32),
        "pucchF234_refInterfBuffer": row(fp16nv(interference), np.float32),
        "pucchF234_refTaBuffer": row(fp16nv(timing), np.float32),
        "pucchF234_refHarqDetStatBuffer": row(harq_status, np.uint8),
        "pucchF234_refCsiPart1DetStatBuffer": row(csi1_status, np.uint8),
        "pucchF234_refCsiPart2DetStatBuffer": row(csi2_status, np.uint8),
    }
    return values, offsets


def _write_polar_refs(
    artifact: h5py.File,
    result: PucchCaseResult,
    cache: PucchArtifactHostCache | None = None,
) -> None:
    records = []
    codewords = []
    crc = []
    for pdu, detection in zip(result.config.pdus, result.detections, strict=True):
        if pdu.format_type not in (2, 3):
            continue
        bits = pdu.harq_bits + pdu.sr_bits + pdu.csi_part1_bits
        if bits < 12:
            continue
        encoded = (
            pdu.symbol_count * pdu.prb_size * 16
            if pdu.format_type == 2
            else int(detection.segment1_llrs.numel())
        )
        parameters = derive_polar_uci_parameters(bits, encoded)
        records.append(
            _compound(
                [
                    ("nCbs", "u1", parameters.nCbs),
                    ("K_cw", "<u2", parameters.K_cw),
                    ("E_cw", "<u4", parameters.E_cw),
                    ("zeroInsertFlag", "u1", parameters.zeroInsertFlag),
                    ("n_cw", "u1", parameters.n_cw),
                    ("N_cw", "<u2", parameters.N_cw),
                    ("E_seg", "<u4", parameters.E_seg),
                    ("nCrcBits", "u1", parameters.nCrcBits),
                ]
            )
        )
        estimate = _host(detection.sequence1, cache).astype(np.uint8).reshape(-1)
        words = np.zeros(int(np.ceil(estimate.size / 32)), dtype="<u4")
        for index, bit in enumerate(estimate):
            words[index // 32] |= np.uint32(bit) << np.uint32(index % 32)
        codewords.append(words.reshape(1, -1))
        crc.append(int(_scalar(detection.crc_error1, cache)))
    if not records:
        return
    artifact.create_dataset("polarUciSegPrms", data=_record_array(records))
    for index, value in enumerate(codewords):
        artifact.create_dataset(f"cbEst{index}", data=value)
    artifact.create_dataset(
        "crcErrorFlags", data=np.asarray(crc, dtype=np.uint8).reshape(1, -1)
    )
    artifact.create_dataset(
        "sizes",
        data=_compound(
            [("nPolCws", "<u2", len(codewords)), ("nPolUciSegs", "<u2", len(records))]
        ),
    )


def write_pucch_gnb_cuphy(
    path: Path | str,
    result: PucchCaseResult,
    artifact_cache: PucchArtifactHostCache | None = None,
) -> Path:
    """Write the detector artifact in detPucch.m save-section order."""

    output = prepare_artifact_path(path)
    config = result.config
    by_format = {
        fmt: [
            (index, pdu, detection)
            for index, (pdu, detection) in enumerate(
                zip(config.pdus, result.detections, strict=True), 1
            )
            if pdu.format_type == fmt
        ]
        for fmt in range(4)
    }
    buffers, offsets = _f234_buffers(result, artifact_cache)

    with create_h5_file(output) as artifact:
        # Static and dynamic PUCCH cell parameters.
        artifact.create_dataset(
            "cellStatPrm",
            data=_compound(
                [
                    ("phyCellId", "<u2", config.carrier.cell_identity),
                    ("nRxAnt", "<u2", config.carrier.gnb_antennas),
                    ("nTxAnt", "<u2", config.carrier.ue_antennas),
                    ("nPrbUlBwp", "<u2", config.carrier.grid_resource_blocks),
                    ("nPrbDlBwp", "<u2", config.carrier.grid_resource_blocks),
                    ("mu", "u1", config.carrier.numerology),
                    ("beta_dmrs", "<f4", 1),
                    ("beta_qam", "<f4", 1),
                    ("listLength", "u1", config.algorithm.list_length),
                ]
            ),
        )
        artifact.create_dataset(
            "cellDynPrm",
            data=_compound(
                [
                    ("pucchHoppingId", "<u2", config.pdus[0].hopping_id),
                    (
                        "slotNum",
                        "<u2",
                        config.slot_index % config.carrier.slots_per_frame,
                    ),
                ]
            ),
        )

        # Format 0/1/2/3 UCI parameters.
        for fmt in range(4):
            artifact.create_dataset(
                f"F{fmt}UciPrms",
                data=_record_array(
                    [
                        _pucch_parameter(pdu, local)
                        for local, (_index, pdu, _detection) in enumerate(
                            by_format[fmt], 1
                        )
                    ]
                ),
            )

        # Format 0/1 UCI reference outputs.
        artifact.create_dataset(
            "F0UcisOutRef",
            data=_record_array(
                [
                    _f01_output(detection, artifact_cache)
                    for _, _, detection in by_format[0]
                ]
            ),
        )
        artifact.create_dataset(
            "F1UcisOutRef",
            data=_record_array(
                [
                    _f01_output(detection, artifact_cache)
                    for _, _, detection in by_format[1]
                ]
            ),
        )
        artifact.create_dataset(
            "cellGrpDynPrm",
            data=_compound(
                [(f"nF{fmt}Ucis", "<u2", len(by_format[fmt])) for fmt in range(4)]
            ),
        )

        # Format 2/3 packed UCI buffers and offsets.
        artifact.create_dataset(
            "pucchF2_refBufferOffsets", data=_record_array(offsets[2])
        )
        artifact.create_dataset(
            "pucchF3_refBufferOffsets", data=_record_array(offsets[3])
        )
        for name, value in buffers.items():
            artifact.create_dataset(name, data=value)

        # Polar decoder and front-end reference buffers.
        _write_polar_refs(artifact, result, artifact_cache)
        artifact.create_dataset(
            "frontEndSizes",
            data=_compound(
                [
                    ("nF2Ucis", "<u2", len(by_format[2])),
                    ("nF3Ucis", "<u2", len(by_format[3])),
                ]
            ),
        )
        for fmt in (2, 3):
            for local, (_, _, detection) in enumerate(by_format[fmt]):
                artifact.create_dataset(
                    f"f{fmt}FrontEndLLRs{local}",
                    data=np.asarray(
                        fp16nv(_host(detection.front_end_llrs, artifact_cache)),
                        dtype=np.float32,
                    ).reshape(1, -1),
                )

        # Frequency-domain detector input.
        receive = _host(result.detector_input, artifact_cache).transpose(2, 1, 0)
        artifact.create_dataset("DataRx", data=_complex16(receive))
    return output


def _matlab_round(value: float) -> int:
    if not np.isfinite(value):
        return 0
    return int(np.floor(value + 0.5) if value >= 0 else np.ceil(value - 0.5))


def _write_fapi_static(artifact: h5py.File, config: PucchCaseConfig) -> None:
    """Write saveTV_FAPI.m's common configuration sections for PUCCH."""

    carrier = config.carrier
    bandwidth = int(
        math.ceil(
            carrier.grid_resource_blocks * 12 * carrier.subcarrier_spacing_hz / 1e6 / 5
        )
        * 5
    )
    artifact.create_dataset("SFN", data=np.zeros((1, 1), dtype="<u4"))
    artifact.create_dataset(
        "BFPforCuphy", data=np.asarray([[config.bfp_width]], dtype="<u4")
    )
    artifact.create_dataset(
        "FixedPointforCuphy", data=np.asarray([[config.fixed_point_width]], dtype="<u4")
    )
    artifact.create_dataset("fhMsgMode", data=np.zeros((1, 1), dtype="<u4"))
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
    artifact.create_dataset(
        "Prach_Config",
        data=_compound(
            [
                ("prachSequenceLength", "<u4", 1),
                ("prachSubCSpacing", "<u4", carrier.numerology),
                ("restrictedSetConfig", "<u4", 0),
                ("numPrachFdOccasions", "<u4", 1),
                ("prachConfigIndex", "<u4", config.prach_configuration_index),
                ("SsbPerRach", "<u4", 0),
                ("prachMultipleCarriersInABand", "<u4", 0),
            ]
        ),
    )
    artifact.create_dataset("n_RO_Config", data=np.ones((1, 1), dtype="<u4"))
    artifact.create_dataset(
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
    _write_precoding_matrices(artifact)
    _write_alg_config(artifact)
    _write_csi_maps(artifact)
    artifact.create_dataset(
        "enable_static_dynamic_beamforming",
        data=np.zeros((1, 1), dtype="<f8"),
    )


def _fapi_pdu(
    pdu: Any,
    detection: Any,
    index: int,
    count: int,
    numerology: int,
    cache: PucchArtifactHostCache | None = None,
) -> np.ndarray:
    threshold = -100.0 if pdu.dtx_threshold == 1 else pdu.dtx_threshold
    fields = [
        ("type", "<u4", 7),
        ("SubcarrierSpacing", "<u4", numerology),
        ("CyclicPrefix", "<u4", 0),
        ("RNTI", "<u4", pdu.rnti),
        ("BWPSize", "<u4", pdu.bwp_size),
        ("BWPStart", "<u4", pdu.bwp_start),
        ("FormatType", "<u4", pdu.format_type),
        ("multiSlotTxIndicator", "<u4", pdu.multi_slot_tx_indicator),
        ("pi2Bpsk", "<u4", pdu.pi2_bpsk),
        ("prbStart", "<u4", pdu.prb_start),
        ("prbSize", "<u4", pdu.prb_size),
        ("StartSymbolIndex", "<u4", pdu.start_symbol),
        ("NrOfSymbols", "<u4", pdu.symbol_count),
        ("freqHopFlag", "<u4", pdu.frequency_hopping),
        ("secondHopPRB", "<u4", pdu.second_hop_prb),
        ("groupHopFlag", "<u4", pdu.group_hopping),
        ("sequenceHopFlag", "<u4", pdu.sequence_hopping),
        ("hoppingId", "<u4", pdu.hopping_id),
        ("InitialCyclicShift", "<u4", pdu.initial_cyclic_shift),
        ("dataScramblingId", "<u4", pdu.data_scrambling_id),
        ("TimeDomainOccIdx", "<u4", pdu.time_domain_occ_index),
        ("PreDftOccIdx", "<u4", pdu.pre_dft_occ_index),
        ("PreDftOccLen", "<u4", pdu.pre_dft_occ_length),
        ("AddDmrsFlag", "<u4", pdu.additional_dmrs),
        ("DmrsScramblingId", "<u4", pdu.dmrs_scrambling_id),
        ("DMRScyclicshift", "<u4", pdu.dmrs_cyclic_shift),
        ("maxCodeRate", "<u4", pdu.max_code_rate),
        ("BitLenSr", "<u4", pdu.sr_bits),
        ("BitLenHarq", "<u4", pdu.harq_bits),
        ("idxUE", "<u4", pdu.ue_index),
        ("DTXthreshold", "<f4", threshold),
    ]
    if pdu.format_type in (0, 1):
        fields.append(("SRFlag", "<u4", pdu.sr_flag))
    else:
        fields.extend(
            [
                ("BitLenCsiPart1", "<u4", pdu.csi_part1_bits),
                ("rankBitOffset", "<u4", pdu.rank_bit_offset),
                ("rankBitSize", "<u4", pdu.rank_bit_size),
            ]
        )
    fields.extend(
        [
            ("numPRGs", "<u4", 1),
            ("prgSize", "<u4", pdu.prb_size if pdu.format_type in (2, 3) else 1),
            ("digBFInterfaces", "<u4", pdu.digital_bf_interfaces),
            ("beamIdx", ("<u4", (len(pdu.beam_indices),)), pdu.beam_indices),
            ("pucchPduIdx", "<u4", index),
            ("lastPucchPdu", "<u4", int(index == count)),
        ]
    )
    if pdu.format_type in (0, 1):
        confidence_value = getattr(detection, "confidence", None)
        sr_value = getattr(detection, "sr_indication", None)
        confidence = (
            int(_scalar(confidence_value, cache)) if confidence_value is not None else 0
        )
        sr = (
            int(_scalar(sr_value, cache))
            if sr_value is not None
            else int(
                pdu.sr_flag and pdu.positive_sr and not _scalar(detection.dtx, cache)
            )
        )
        fields.extend(
            [
                (
                    "taEstMicroSec",
                    "<f4",
                    float(_scalar(detection.timing_microseconds, cache)),
                ),
                ("nBits", "<u4", pdu.harq_bits),
                ("SRindication", "<u4", sr),
                ("SRconfidenceLevel", "<u4", confidence),
                ("HarqconfidenceLevel", "<u4", confidence),
                ("snrdB", "<f4", float(_scalar(detection.sinr_db, cache))),
                ("RSSI", "<f4", float(_scalar(detection.rssi_db, cache))),
                ("RSRP", "<f4", float(_scalar(detection.rsrp_db, cache))),
            ]
        )
    else:
        statuses = _detection_statuses(pdu, detection, cache)
        num_harq = (
            pdu.harq_bits + pdu.sr_bits + pdu.csi_part1_bits
            if pdu.format_type == 3
            else pdu.harq_bits
        )
        fields.extend(
            [
                (
                    "taEstMicroSec",
                    "<f4",
                    float(_scalar(detection.timing_microseconds, cache)),
                ),
                ("NumHarq", "<u4", num_harq),
                ("snrdB", "<f4", float(_scalar(detection.sinr_db, cache))),
                ("RSSI", "<f4", float(_scalar(detection.rssi_db, cache))),
                ("RSRP", "<f4", float(_scalar(detection.rsrp_db, cache))),
                ("InterfDB", "<f4", float(_scalar(detection.interference_db, cache))),
                ("DTX", "<u4", int(_scalar(detection.dtx, cache))),
                ("HarqDetectionStatus", "<u4", statuses[0]),
                ("CsiPart1DetectionStatus", "<u4", statuses[1]),
                ("CsiPart2DetectionStatus", "<u4", statuses[2]),
            ]
        )
    fields.extend([("idxInd", "<u4", index), ("nInd", "<u4", 1)])
    if pdu.format_type in (2, 3):
        fields.append(("UciP1ToP2Crpd_numPart2s", "<u4", pdu.csi_part2_reports))
    return _compound(fields)


def _encode_pucch_timing_advance(
    format_type: int,
    payload: np.ndarray,
    dtx: int,
    timing_microseconds: float,
    numerology: int,
) -> tuple[int, int]:
    """Encode the FAPI timing-advance index/nanoseconds, retaining sentinels."""

    timing_advance = 0xFFFF
    timing_nano = -1
    valid = (format_type == 1 and payload.size and payload[0] != 2) or (
        format_type in (2, 3) and not dtx
    )
    if valid:
        tc = 1 / (480e3 * 4096)
        timing_advance = min(
            63,
            max(
                0,
                _matlab_round(
                    timing_microseconds * 1e-6 / (16 * 64 * tc / 2**numerology)
                )
                + 31,
            ),
        )
        timing_nano = min(16800, max(-16800, _matlab_round(1000 * timing_microseconds)))
    return timing_advance, timing_nano


def _pucch_format01_indication_fields(
    pdu: Any,
    detection: Any,
    snr: float,
    dtx: int,
    cache: PucchArtifactHostCache | None,
) -> list[tuple[str, str, int]]:
    """Prepare the format-0/1 CQI, SR, confidence and HARQ-count fields."""

    confidence_value = getattr(detection, "confidence", None)
    sr_value = getattr(detection, "sr_indication", None)
    confidence = (
        int(_scalar(confidence_value, cache)) if confidence_value is not None else 0
    )
    sr = (
        int(_scalar(sr_value, cache))
        if sr_value is not None
        else int(pdu.sr_flag and pdu.positive_sr and not dtx)
    )
    return [
        (
            "UL_CQI",
            "<u4",
            255
            if pdu.format_type == 0
            else min(255, max(0, _matlab_round((snr + 64) * 2))),
        ),
        ("SRindication", "<u4", sr),
        ("SRconfidenceLevel", "<u4", confidence),
        ("NumHarq", "<u4", pdu.harq_bits),
        ("HarqconfidenceLevel", "<u4", confidence),
    ]


def _write_fapi_indication(
    artifact: h5py.File,
    pdu: Any,
    detection: Any,
    index: int,
    numerology: int,
    cache: PucchArtifactHostCache | None = None,
) -> None:
    calibration = 48.68
    fmt = pdu.format_type
    snr = float(_scalar(detection.sinr_db, cache))
    rssi = float(_scalar(detection.rssi_db, cache))
    rsrp = float(_scalar(detection.rsrp_db, cache))
    interference = float(_scalar(detection.interference_db, cache))
    dtx = int(_scalar(detection.dtx, cache))
    timing = float(_scalar(detection.timing_microseconds, cache))
    payload = _host(detection.sequence1, cache).astype(np.uint32)
    if fmt == 1:
        payload = np.pad(payload, (0, max(0, 2 - payload.size)), constant_values=0)
    timing_advance, timing_nano = _encode_pucch_timing_advance(
        format_type=fmt,
        payload=payload,
        dtx=dtx,
        timing_microseconds=timing,
        numerology=numerology,
    )
    fields = [
        ("TimingAdvance", "<u2", timing_advance),
        ("TimingAdvanceNano", "<i2", timing_nano),
        (
            "RSSI",
            "<u2",
            min(1280, max(0, _matlab_round((rssi - calibration + 128) * 10))),
        ),
        (
            "RSRP",
            "<u2",
            min(1280, max(0, _matlab_round((rsrp - calibration + 140) * 10))),
        ),
        (
            "SNR",
            "<i2",
            -1 if fmt == 0 else min(32767, max(-32767, _matlab_round(snr / 0.002))),
        ),
        ("idxPdu", "<u4", index),
        ("type", "<u4", 17),
        ("PucchFormat", "<u4", fmt),
    ]
    if fmt in (2, 3):
        fields.append(
            (
                "noiseVardB",
                "<i2",
                min(
                    1520, max(0, _matlab_round(10 * (interference - calibration + 152)))
                ),
            )
        )
    if fmt in (0, 1):
        fields.extend(
            _pucch_format01_indication_fields(
                pdu=pdu, detection=detection, snr=snr, dtx=dtx, cache=cache
            )
        )
        artifact.create_dataset(f"IND{index}", data=_compound(fields))
        bits = payload[: pdu.harq_bits].reshape(-1, 1)
        artifact.create_dataset(f"IND{index}_HarqValue", data=bits)
        artifact.create_dataset(
            f"IND{index}_HarqValueFapi1002",
            data=bits if bits.size and bits[0, 0] == 2 else 1 - bits,
        )
    else:
        statuses = _detection_statuses(pdu, detection, cache)
        fields.extend(
            [
                ("UL_CQI", "<u4", max(0, _matlab_round(snr + 64) * 2)),
                ("SrBitLen", "<u4", pdu.sr_bits),
                ("HarqDetectionStatus", "u1", statuses[0]),
                ("CsiPart1DetectionStatus", "u1", statuses[1]),
                ("CsiPart2DetectionStatus", "u1", statuses[2]),
                ("HarqCrc", "<u4", 2 if dtx or payload.size < 12 else 0),
                ("BitLenHarq", "<u4", pdu.harq_bits),
            ]
        )
        cursor = pdu.harq_bits
        sr = payload[cursor : cursor + pdu.sr_bits]
        cursor += pdu.sr_bits
        csi1 = payload[cursor : cursor + pdu.csi_part1_bits]
        if pdu.format_type in (2, 3):
            fields.extend(
                [
                    ("CsiPart1Crc", "<u4", 2 if dtx else 0),
                    ("CsiPart1BitLen", "<u4", csi1.size),
                ]
            )
        if pdu.format_type == 3:
            fields.extend(
                [("CsiPart2Crc", "<u4", 2 if dtx else 0), ("CsiPart2BitLen", "<u4", 0)]
            )
        artifact.create_dataset(f"IND{index}", data=_compound(fields))
        for suffix, value in (
            ("SrPayload", sr),
            ("HarqPayload", payload[: pdu.harq_bits]),
            ("CsiPart1Payload", csi1),
            *(
                ([("CsiPart2Payload", np.empty(0, dtype=np.uint32))])
                if pdu.format_type == 3
                else []
            ),
        ):
            artifact.create_dataset(
                f"IND{index}_{suffix}",
                data=np.zeros((0, 0), dtype="<u4")
                if value.size == 0
                else value.reshape(1, -1),
            )


def write_pucch_fapi(
    path: Path | str,
    result: PucchCaseResult,
    artifact_cache: PucchArtifactHostCache | None = None,
) -> Path:
    """Write PUCCH FAPI data in saveTV_FAPI.m section order."""

    output = prepare_artifact_path(path)
    config = result.config
    carrier = config.carrier
    detector = _host(result.detector_input, artifact_cache)
    receive = detector.transpose(2, 1, 0)
    compression_source = _host(
        result.detector_input if config.force_receive_zero else result.raw_receive,
        artifact_cache,
    )
    compressed, _ = oran_compress(
        compression_source,
        1,
        maximum_resource_elements=carrier.subcarriers,
    )

    with create_h5_file(output) as artifact:
        # Global, cell, PRACH, precoding, algorithm, and CSI-map configuration.
        _write_fapi_static(artifact, config)
        artifact.create_dataset(
            "nPdu", data=np.asarray([[config.ue_count]], dtype="<u4")
        )

        # Per-PDU parameters, payloads, and UCI indications.
        for index, (pdu, detection) in enumerate(
            zip(config.pdus, result.detections, strict=True), 1
        ):
            artifact.create_dataset(
                f"PDU{index}",
                data=_fapi_pdu(
                    pdu=pdu,
                    detection=detection,
                    index=index,
                    count=config.ue_count,
                    numerology=carrier.numerology,
                    cache=artifact_cache,
                ),
            )
            payload = _host(detection.sequence1, artifact_cache).astype("<u4")
            if pdu.format_type in (0, 1):
                payload = np.pad(payload, (0, max(0, 2 - payload.size))).reshape(-1, 1)
            else:
                payload = payload.reshape(1, -1)
            artifact.create_dataset(f"PDU{index}_payload", data=payload)
            _write_fapi_indication(
                artifact=artifact,
                pdu=pdu,
                detection=detection,
                index=index,
                numerology=carrier.numerology,
                cache=artifact_cache,
            )

        # Main UL grid and its FP16/BFP/fixed-point representations.
        artifact.create_dataset("X_tf_fp16", data=_complex16(receive))
        artifact.create_dataset("X_tf_cSamples_bfp14", data=compressed[0].T)
        artifact.create_dataset("X_tf_cSamples_bfp9", data=compressed[1].T)
        artifact.create_dataset("X_tf_fx", data=oran_fixed_point(detector))

        # Optional PRACH grid carried beside PUCCH in a mixed UL slot.
        if result.raw_prach_receive is not None:
            prach_internal = _host(result.raw_prach_receive, artifact_cache)
            prach = prach_internal.T
            prach_compressed, _ = oran_compress(
                prach_internal,
                1,
                maximum_resource_elements=carrier.subcarriers,
            )
            artifact.create_dataset("nPrach", data=np.ones((1, 1), dtype="<u4"))
            artifact.create_dataset("X_tf_prach_1_fp16", data=_complex16(prach))
            artifact.create_dataset(
                "X_tf_prach_1_cSamples_bfp14", data=prach_compressed[0].T
            )
            artifact.create_dataset(
                "X_tf_prach_1_cSamples_bfp9", data=prach_compressed[1].T
            )
            artifact.create_dataset(
                "X_tf_prach_1_fx", data=oran_fixed_point(prach_internal)
            )

        # Empty fronthaul-message lists for native PUCCH campaigns.
        artifact.create_dataset("nMsg", data=np.zeros((1, 1), dtype="<u4"))
        artifact.create_dataset("nMsg_new", data=np.zeros((1, 1), dtype="<u4"))
    return output


__all__ = [
    "materialize_pucch_artifact_host",
    "pucch_config_document",
    "write_pucch_config_yaml",
    "write_pucch_fapi",
    "write_pucch_gnb_cuphy",
    "write_pucch_ue_cuphy",
    "write_pucch_ue_transmit",
]
