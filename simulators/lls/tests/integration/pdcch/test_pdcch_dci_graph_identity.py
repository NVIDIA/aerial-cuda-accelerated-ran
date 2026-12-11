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

"""PDCCH prepared-value and graph identities include effective DCI payloads."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from typing import Any

import pytest
import torch

from aerial_lls.interop.matlab.structure import MatlabStruct, struct
from aerial_lls.pdcch import waveform
from aerial_lls.pdcch.config import build_system
from aerial_lls.pdcch.dci.uplink import Dci00
from aerial_lls.pdcch.pdu import build_pdcch_pdu
from aerial_lls.runtime.numerical_policy import RuntimeConfig


def _semantic_message(modulation_coding: int) -> Dci00:
    return Dci00(
        bwp_size_rb=52,
        frequency_domain_resources=127,
        time_domain_resources=2,
        modulation_coding=modulation_coding,
        new_data_indicator=1,
        harq_process_number=3,
    )


_GeneratedPdcch = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def _case() -> tuple[Any, MatlabStruct]:
    system = build_system(2001, gen_tv=False)
    configured = system.pdcch[0]
    configured.testModel = 0
    configured.numDlDci = 1
    configured.DCI[0].seed = 0
    configured.DCI[0].Payload = []
    return system, struct(Config=system)


def _fake_generator(
    calls: list[int],
) -> Callable[[list[MatlabStruct], torch.Tensor], _GeneratedPdcch]:
    def generate(params: list[MatlabStruct], value: torch.Tensor) -> _GeneratedPdcch:
        bits = tuple(int(bit) for bit in params[0].DciParams[0].Payload)
        marker = sum((index + 1) * bit for index, bit in enumerate(bits))
        calls.append(marker)
        delta = torch.zeros_like(value)
        delta.reshape(-1)[0] = marker
        empty = torch.empty(0, dtype=torch.int64, device=value.device)
        return delta, empty, empty

    return generate


def _prepared_policy() -> RuntimeConfig:
    return RuntimeConfig.create(
        device="cpu",
        fidelity="exact",
        precision="fp64",
        noise_backend="threefry",
        backend="prepared",
    )


def test_payload_identity_is_reused_until_payload_mutates() -> None:
    _system, mac = _case()
    pdu = build_pdcch_pdu(mac, 1, semantic_dci=[_semantic_message(1)])

    first = waveform._payload_identity([pdu])
    second = waveform._payload_identity([pdu])

    assert second is first

    pdu.DCI[0].Payload[12] = 1 - pdu.DCI[0].Payload[12]
    mutated = waveform._payload_identity([pdu])

    assert mutated is not first
    assert waveform._payload_identity([pdu]) is mutated


def test_deepcopied_pdu_retains_independent_mutation_tracking() -> None:
    _system, mac = _case()
    original = build_pdcch_pdu(mac, 1, semantic_dci=[_semantic_message(1)])

    cloned = deepcopy(original)
    original_identity = waveform._payload_identity([original])
    cloned_identity = waveform._payload_identity([cloned])
    cloned.DCI[0].Payload[12] = 1 - cloned.DCI[0].Payload[12]

    assert waveform._payload_identity([cloned]) != cloned_identity
    assert waveform._payload_identity([original]) == original_identity


def test_equal_geometry_different_semantic_payloads_prepare_distinct_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    system, mac = _case()
    first_pdu = build_pdcch_pdu(mac, 1, semantic_dci=[_semantic_message(1)])
    second_pdu = build_pdcch_pdu(mac, 1, semantic_dci=[_semantic_message(2)])
    calls: list[int] = []
    monkeypatch.setattr(waveform, "genPdcch_cuphy", _fake_generator(calls))
    monkeypatch.setattr(waveform, "_sim_ctrl", lambda: system.SimCtrl)

    with _prepared_policy().activated():
        first = waveform.genPdcch(
            [first_pdu], system.table, system.carrier, torch.zeros(4, 1, 1)
        )
        second = waveform.genPdcch(
            [second_pdu], system.table, system.carrier, torch.zeros(4, 1, 1)
        )

    assert len(calls) == 2
    assert calls[0] != calls[1]
    assert not torch.equal(first, second)


def test_graph_key_contains_semantic_payload_fingerprint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    system, mac = _case()
    pdu = build_pdcch_pdu(mac, 1, semantic_dci=[_semantic_message(7)])
    calls: list[int] = []
    keys: list[tuple[object, ...]] = []
    monkeypatch.setattr(waveform, "genPdcch_cuphy", _fake_generator(calls))
    monkeypatch.setattr(waveform, "_sim_ctrl", lambda: system.SimCtrl)

    def execute(
        _owner: object,
        key: tuple[object, ...],
        function: Callable[[torch.Tensor], _GeneratedPdcch],
        inputs: torch.Tensor,
        **_options: object,
    ) -> _GeneratedPdcch:
        keys.append(key)
        return function(inputs)

    monkeypatch.setattr(waveform, "execute_channel_graph", execute)

    with _prepared_policy().activated():
        waveform.genPdcch([pdu], system.table, system.carrier, torch.zeros(4, 1, 1))

    assert keys[0][-1] == (pdu.DCI[0].PayloadFingerprint,)


def test_graph_key_fingerprints_external_raw_pdu_bits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    system, mac = _case()
    first_pdu = build_pdcch_pdu(mac, 1, semantic_dci=[_semantic_message(8)])
    second_pdu = build_pdcch_pdu(mac, 1, semantic_dci=[_semantic_message(9)])
    for pdu in (first_pdu, second_pdu):
        pdu.DCI[0].Payload = list(pdu.DCI[0].Payload)
        object.__delattr__(pdu.DCI[0], "PayloadFingerprint")
        object.__delattr__(pdu.DCI[0], "PayloadBitsFingerprint")
        object.__delattr__(pdu, "PayloadIdentity")
        object.__delattr__(pdu, "PayloadIdentitySources")
        object.__delattr__(pdu, "PayloadIdentityVersions")
    calls: list[int] = []
    keys: list[tuple[object, ...]] = []
    monkeypatch.setattr(waveform, "genPdcch_cuphy", _fake_generator(calls))
    monkeypatch.setattr(waveform, "_sim_ctrl", lambda: system.SimCtrl)

    def execute(
        _owner: object,
        key: tuple[object, ...],
        function: Callable[[torch.Tensor], _GeneratedPdcch],
        inputs: torch.Tensor,
        **_options: object,
    ) -> _GeneratedPdcch:
        keys.append(key)
        return function(inputs)

    monkeypatch.setattr(waveform, "execute_channel_graph", execute)

    with _prepared_policy().activated():
        waveform.genPdcch(
            [first_pdu], system.table, system.carrier, torch.zeros(4, 1, 1)
        )
        waveform.genPdcch(
            [second_pdu], system.table, system.carrier, torch.zeros(4, 1, 1)
        )

    first_identity = keys[0][-1]
    second_identity = keys[1][-1]
    assert first_identity != second_identity
    assert all(len(fingerprint) == 64 for fingerprint in first_identity)
    assert all(len(fingerprint) == 64 for fingerprint in second_identity)


def test_graph_key_does_not_trust_stale_pdu_fingerprint_after_payload_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    system, mac = _case()
    pdu = build_pdcch_pdu(mac, 1, semantic_dci=[_semantic_message(10)])
    calls: list[int] = []
    keys: list[tuple[object, ...]] = []
    monkeypatch.setattr(waveform, "genPdcch_cuphy", _fake_generator(calls))
    monkeypatch.setattr(waveform, "_sim_ctrl", lambda: system.SimCtrl)

    def execute(
        _owner: object,
        key: tuple[object, ...],
        function: Callable[[torch.Tensor], _GeneratedPdcch],
        inputs: torch.Tensor,
        **_options: object,
    ) -> _GeneratedPdcch:
        keys.append(key)
        return function(inputs)

    monkeypatch.setattr(waveform, "execute_channel_graph", execute)

    with _prepared_policy().activated():
        waveform.genPdcch([pdu], system.table, system.carrier, torch.zeros(4, 1, 1))
        pdu.DCI[0].Payload[12] = 1 - pdu.DCI[0].Payload[12]
        waveform.genPdcch([pdu], system.table, system.carrier, torch.zeros(4, 1, 1))

    assert keys[0][-1] != keys[1][-1]
