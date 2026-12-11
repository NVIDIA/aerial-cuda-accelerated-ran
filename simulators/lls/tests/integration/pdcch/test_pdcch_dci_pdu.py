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

"""Semantic DCI integration and legacy PDCCH payload compatibility gates."""

from __future__ import annotations

import importlib
from pathlib import Path

import h5py
import pytest

from aerial_lls.artifacts.fapi import savePdu
from aerial_lls.interop.matlab.payload import matlab_threefry_payload_bits
from aerial_lls.interop.matlab.structure import MatlabStruct, struct
from aerial_lls.pdcch.config import build_system, config_case_ids
from aerial_lls.pdcch.dci.encode import encode_dci
from aerial_lls.pdcch.dci.group_common import Dci20
from aerial_lls.pdcch.dci.model import DciPayload
from aerial_lls.pdcch.dci.uplink import Dci00
from aerial_lls.pdcch.pdu import build_pdcch_pdu
from aerial_lls.sim.slots.downlink_pdu import build_downlink_pdu


def _semantic_mac() -> MatlabStruct:
    system = build_system(2001, gen_tv=False)
    pdcch = system.pdcch[0]
    pdcch.testModel = 0
    pdcch.numDlDci = 1
    dci = pdcch.DCI[0]
    dci.seed = 0
    dci.Payload = []
    return struct(Config=system)


def _message(*, modulation_coding: int = 10) -> Dci00:
    return Dci00(
        bwp_size_rb=52,
        frequency_domain_resources=127,
        time_domain_resources=2,
        modulation_coding=modulation_coding,
        new_data_indicator=1,
        redundancy_version=0,
        harq_process_number=3,
        tpc_command=1,
    )


def test_semantic_message_derives_pdu_payload_size_metadata_and_fingerprint() -> None:
    mac = _semantic_mac()
    expected = encode_dci(_message())

    pdu = build_pdcch_pdu(mac, 1, semantic_dci=[_message()])
    item = pdu.DCI[0]

    assert item.Payload == list(expected.bits)
    assert isinstance(item.Payload, list)
    assert item.PayloadSizeBits == expected.aligned_width
    assert item.DciFormat == "0_0"
    assert item.PayloadFingerprint == expected.fingerprint


def test_preencoded_payload_is_consumed_without_reencoding() -> None:
    mac = _semantic_mac()
    expected = encode_dci(
        Dci20(
            block_widths=[3, 4],
            slot_format_indicators=[5, 9],
            aligned_width=12,
        )
    )

    pdu = build_pdcch_pdu(mac, 1, semantic_dci=[expected])
    item = pdu.DCI[0]

    assert item.Payload == list(expected.bits)
    assert item.PayloadSizeBits == 12
    assert item.DciFormat == "2_0"
    assert item.PayloadFingerprint == expected.fingerprint


def test_downlink_dispatcher_threads_semantic_dci_only_to_pdcch() -> None:
    mac = _semantic_mac()

    pdu = build_downlink_pdu(mac, "pdcch", 1, semantic_dci=[_message()])
    assert pdu.DCI[0].DciFormat == "0_0"

    with pytest.raises(ValueError, match="only supported for pdcch"):
        build_downlink_pdu(mac, "ssb", 1, semantic_dci=[_message()])


def test_semantic_count_must_match_selected_dci_entries() -> None:
    mac = _semantic_mac()
    with pytest.raises(ValueError, match="count must match"):
        build_pdcch_pdu(mac, 1, semantic_dci=[])
    with pytest.raises(ValueError, match="count must match"):
        build_pdcch_pdu(mac, 1, semantic_dci=[_message(), _message()])


def test_semantic_input_rejects_unsupported_objects() -> None:
    mac = _semantic_mac()
    with pytest.raises(TypeError, match="DciMessage or DciPayload"):
        build_pdcch_pdu(mac, 1, semantic_dci=[object()])


@pytest.mark.parametrize("conflict", ["raw", "seed", "test_model"])
def test_semantic_input_rejects_ambiguous_legacy_payload_sources(
    conflict: str,
) -> None:
    mac = _semantic_mac()
    dci = mac.Config.pdcch[0].DCI[0]
    if conflict == "raw":
        dci.Payload = [0]
    elif conflict == "seed":
        dci.seed = 1
    else:
        mac.Config.pdcch[0].testModel = 1

    with pytest.raises(ValueError, match="conflicts with legacy"):
        build_pdcch_pdu(mac, 1, semantic_dci=[_message()])


def test_semantic_payload_is_available_even_when_legacy_generation_is_disabled() -> (
    None
):
    mac = _semantic_mac()
    pdu = build_pdcch_pdu(
        mac,
        1,
        generate_payload=False,
        semantic_dci=[_message()],
    )
    assert pdu.DCI[0].Payload == list(encode_dci(_message()).bits)


def test_legacy_payload_paths_remain_bit_exact_for_all_catalog_cases() -> None:
    for case_id in config_case_ids():
        system = build_system(case_id, gen_tv=False)
        mac = struct(Config=system)
        for alloc_index, configured_pdcch in enumerate(system.pdcch, 1):
            pdu = build_pdcch_pdu(mac, alloc_index)
            selected = configured_pdcch.DCI[: int(configured_pdcch.numDlDci)]
            assert len(pdu.DCI) == len(selected)
            for source, emitted in zip(selected, pdu.DCI, strict=True):
                expected_size = (
                    6 * 9 * 2
                    if configured_pdcch.testModel
                    else int(source.PayloadSizeBits)
                )
                if configured_pdcch.testModel or source.seed > 0 or not source.Payload:
                    expected_bits = matlab_threefry_payload_bits(
                        source.seed,
                        expected_size,
                        control=system.SimCtrl,
                    )
                else:
                    expected_bits = source.Payload
                assert emitted.PayloadSizeBits == expected_size
                assert emitted.Payload == expected_bits
                assert len(emitted.PayloadFingerprint) == 64
                assert set(emitted.PayloadFingerprint) <= set("0123456789abcdef")


@pytest.mark.parametrize("payload_source", ["raw", "seeded", "semantic"])
def test_pdcch_payload_sources_remain_fapi_serializable(
    tmp_path: Path,
    payload_source: str,
) -> None:
    system = build_system(2001, gen_tv=False)
    configured = system.pdcch[0]
    configured.testModel = 0
    configured.numDlDci = 1
    if payload_source == "seeded":
        configured.DCI[0].seed = 2001
        configured.DCI[0].Payload = []
    elif payload_source == "semantic":
        configured.DCI[0].seed = 0
        configured.DCI[0].Payload = []
    else:
        configured.DCI[0].seed = 0
    pdu = build_pdcch_pdu(
        struct(Config=system),
        1,
        semantic_dci=[_message()] if payload_source == "semantic" else None,
    )

    with h5py.File(tmp_path / f"pdcch-{payload_source}.h5", "w") as artifact:
        savePdu(
            h5File=artifact,
            pdu=pdu,
            idxPdu=1,
            SimCtrl=system.SimCtrl,
            carrier=system.carrier,
        )

    with h5py.File(tmp_path / f"pdcch-{payload_source}.h5") as artifact:
        assert "PDU1" in artifact
        assert "PDU1_DCI1" in artifact
        assert "PDU1_DCI1_Payload" in artifact


def test_curated_dci_symbols_are_exported_from_pdcch_namespaces() -> None:
    dci = importlib.import_module("aerial_lls.pdcch.dci")
    pdcch = importlib.import_module("aerial_lls.pdcch")
    expected = {
        "Dci00",
        "Dci01",
        "Dci01Widths",
        "Dci10Crnti",
        "Dci10PRnti",
        "Dci10RaRnti",
        "Dci10SiRnti",
        "Dci11",
        "Dci11Widths",
        "Dci20",
        "Dci21",
        "Dci22",
        "Dci22Block",
        "Dci23",
        "Dci23Block",
        "Dci24",
        "Dci25",
        "DciFormat",
        "DciPayload",
        "encode_dci",
    }

    assert expected <= set(dci.__all__)
    assert expected <= set(pdcch.__all__)
    assert not hasattr(dci, "_pack_unsigned")
    assert pdcch.DciPayload is DciPayload
