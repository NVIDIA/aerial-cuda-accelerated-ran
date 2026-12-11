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

"""Numerical-neutral contract tests for the public DL channel facades."""

from __future__ import annotations

import importlib
from types import SimpleNamespace

import pytest
import torch

from aerial_lls.bfw.transmitter import generate_bfw
from aerial_lls.csirs.receiver import receive_csirs
from aerial_lls.csirs.transmitter import transmit_csirs
from aerial_lls.pdcch.receiver import receive_pdcch
from aerial_lls.pdcch.transmitter import transmit_pdcch
from aerial_lls.pdsch.receiver import receive_pdsch
from aerial_lls.pdsch.transmitter import transmit_pdsch
from aerial_lls.ssb.receiver import receive_ssb
from aerial_lls.ssb.transmitter import transmit_ssb


def test_ssb_facades_preserve_kernel_arguments_and_results(monkeypatch) -> None:
    tx_kernel = importlib.import_module("aerial_lls.ssb.waveform")
    rx_kernel = importlib.import_module("aerial_lls.ssb.detector")
    grid = torch.zeros((4, 2, 1), dtype=torch.complex64)
    pdu, config, carrier = object(), object(), object()
    monkeypatch.setattr(tx_kernel, "genSsb", lambda pdus, cfg, car, value: value.add(1))
    monkeypatch.setattr(
        rx_kernel, "detSsb", lambda value, cfg, car, received: (b"pbch", 0)
    )

    transmitted = transmit_ssb(
        pdu_list=(pdu,), ssb_config=config, carrier=carrier, resource_grid=grid
    )
    received = receive_ssb(
        pdu=pdu,
        ssb_config=config,
        carrier=carrier,
        resource_grid=transmitted.resource_grid,
    )

    assert transmitted.pdu_list == (pdu,)
    assert torch.all(transmitted.resource_grid == 1)
    assert received.payload == b"pbch"
    assert received.error == 0


def test_pdcch_facades_preserve_group_results(monkeypatch) -> None:
    tx_kernel = importlib.import_module("aerial_lls.pdcch.waveform")
    rx_kernel = importlib.import_module("aerial_lls.pdcch.detector")
    grid = torch.zeros((4, 2, 1), dtype=torch.complex64)
    pdus = (object(), object())
    monkeypatch.setattr(
        tx_kernel, "genPdcch", lambda values, table, carrier, value: value.add(2)
    )
    monkeypatch.setattr(
        rx_kernel, "detPdcch", lambda values, table, carrier, value: [1, 2]
    )

    transmitted = transmit_pdcch(
        pdu_list=pdus, tables=object(), carrier=object(), resource_grid=grid
    )
    received = receive_pdcch(
        pdu_list=pdus,
        tables=object(),
        carrier=object(),
        resource_grid=transmitted.resource_grid,
    )

    assert transmitted.pdu_list == pdus
    assert received.outputs == (1, 2)


def test_pdsch_facades_preserve_state_and_deferred_artifact(monkeypatch) -> None:
    tx_kernel = importlib.import_module("aerial_lls.pdsch.waveform")
    rx_kernel = importlib.import_module("aerial_lls.pdsch.detector")
    grid = torch.zeros((4, 2, 1), dtype=torch.complex64)
    pdu = object()
    state = SimpleNamespace(
        Xtf=grid + 1,
        Xtf1=grid + 2,
        Xtf_remap="tx-remap",
        Xtf_remap_trsnzp="tx-transpose",
        PdschParamsList=["params"],
        pdsch_payload_list=[torch.ones(1)],
        txDataList=["tx-data"],
    )
    monkeypatch.setattr(tx_kernel, "genPdsch", lambda *args, **kwargs: state)
    monkeypatch.setattr(
        rx_kernel,
        "detPdsch",
        lambda *args, **kwargs: (["payload"], "rx-remap", "snapshot"),
    )

    transmitted = transmit_pdsch(
        pdu_list=(pdu,), tables=object(), carrier=object(), resource_grid=grid
    )
    received = receive_pdsch(
        pdu_list=(pdu,),
        tables=object(),
        carrier=object(),
        resource_grid=grid,
        artifact_mode="defer",
    )

    assert transmitted.compatibility_state is state
    assert transmitted.params == ("params",)
    assert received.outputs == ("payload",)
    assert received.artifact_snapshot == "snapshot"


def test_pdsch_owns_the_pusch_style_composition_contract() -> None:
    from aerial_lls.pdsch.receiver import PdschPuschStyleRequest

    grid = torch.zeros((4, 2, 1), dtype=torch.complex64)
    noiseless = grid + 1
    pdus = (object(), object())
    request = PdschPuschStyleRequest(
        pdu_list=pdus,
        tables="table",
        carrier="carrier",
        resource_grid=grid,
        noiseless_resource_grid=noiseless,
    )

    assert request.pdu_list == pdus
    assert request.tables == "table"
    assert request.carrier == "carrier"
    assert request.resource_grid is grid
    assert request.noiseless_resource_grid is noiseless


def test_slot_composition_returns_the_pdsch_owned_result(monkeypatch) -> None:
    from aerial_lls.pdsch.receiver import PdschPuschStyleRequest

    composition = importlib.import_module("aerial_lls.sim.slots.pdsch_pusch_receiver")
    grid = torch.zeros((4, 2, 1), dtype=torch.complex64)
    pdus = (object(),)
    monkeypatch.setattr(
        composition,
        "_det_pusch",
        lambda *_args: (("decoded",), None),
    )

    result = composition.receive_pdsch_with_pusch_detector(
        PdschPuschStyleRequest(
            pdu_list=pdus,
            tables=object(),
            carrier=object(),
            resource_grid=grid,
            noiseless_resource_grid=grid,
        )
    )

    assert result.outputs == ("decoded",)
    assert result.pdu_list == pdus
    assert result.remapped_grid == ()


def test_csirs_facades_preserve_remap_products(monkeypatch) -> None:
    tx_kernel = importlib.import_module("aerial_lls.csirs.waveform")
    rx_kernel = importlib.import_module("aerial_lls.csirs.detector")
    grid = torch.zeros((4, 2, 1), dtype=torch.complex64)
    monkeypatch.setattr(
        tx_kernel,
        "genCsirs",
        lambda pdus, table, carrier, value: (value + 1, "remap", "transpose"),
    )
    monkeypatch.setattr(
        rx_kernel,
        "detCsirs",
        lambda pdus, table, carrier, value: (["estimate"], "rx-remap"),
    )

    transmitted = transmit_csirs((object(),), object(), object(), grid)
    received = receive_csirs(
        pdu_list=(object(),), tables=object(), carrier=object(), resource_grid=grid
    )

    assert transmitted.remapped_grid == "remap"
    assert transmitted.remapped_transpose == "transpose"
    assert received.outputs == ("estimate",)


def test_bfw_exposes_generation_not_a_fake_radio_receiver(monkeypatch) -> None:
    kernel = importlib.import_module("aerial_lls.bfw.generator")
    monkeypatch.setattr(
        kernel,
        "genBfw",
        lambda pdus, carrier, database, algorithm: (["weights"], [b"packed"]),
    )

    result = generate_bfw(
        pdu_list=(object(),),
        carrier=object(),
        srs_estimate_database=object(),
        power_normalization_algorithm=1,
    )

    assert result.weights == ("weights",)
    assert result.compressed_weights == (b"packed",)


@pytest.mark.parametrize("pdsch", [False, True])
@pytest.mark.parametrize("early_harq", [False, True])
def test_pusch_detector_publishes_sparse_group_results_in_pdu_order(
    monkeypatch, pdsch, early_harq
):
    from aerial_lls.interop.matlab.structure import struct
    from aerial_lls.sim.slots import pdsch_pusch_receiver as receiver

    indices = ([4, 1], [0, 3])
    groups = [struct(idxPdu=value, nlUeg=2) for value in indices]
    params = [struct(index=index) for index in range(5)]
    payloads = [torch.tensor([index]) for index in range(5)]
    cb_errors = [[index + 10] for index in range(5)]
    rx_data = [
        struct(
            dataEvmSignalEnergy=index + 1, dataEvmErrorEnergy=0, dataEvmPostEqSnrDb=20
        )
        for index in range(5)
    ]
    uci = [struct(G_harq=index) for index in range(5)]
    state = object()
    monkeypatch.setattr(receiver, "_pusch_detector_ue_groups", lambda *_: (2, groups))
    monkeypatch.setattr(
        receiver,
        "_derive_pusch_detector_group_params",
        lambda *, pduList, carrier, nUeInUeg, UegList, idxUeg, puschTable: struct(
            PuschParams=[params[index] for index in indices[idxUeg]]
        ),
    )
    observed_references = []

    def detect(*, PuschParamsUeg, data_reference_symbols, **_kwargs):
        selected = [value.index for value in PuschParamsUeg.PuschParams]
        observed_references.append(data_reference_symbols)
        return (
            [payloads[index] for index in selected],
            [index % 2 for index in selected],
            [cb_errors[index] for index in selected],
            [rx_data[index] for index in selected],
            state,
            [uci[index] for index in selected],
            0,
            [],
        )

    def early_measurement(*, rxDataUeg, **_kwargs):
        for row in rxDataUeg:
            row.dmrsEvmSignalEnergy = 12
            row.dmrsEvmErrorEnergy = 0
            row.dmrsEvmPostEqSnrDb = 30
            row.equationPostEqSinrDb = [30]
        return rxDataUeg

    monkeypatch.setattr(receiver, "detPusch_cuphy", detect)
    monkeypatch.setattr(
        receiver, "detPusch_cuphy_early_harq_measurement", early_measurement
    )
    captured = []
    monkeypatch.setattr(
        receiver,
        "_request_pusch_detector_receiver_artifact",
        lambda **kwargs: captured.append(kwargs) or "synthetic",
    )
    control = struct(
        usePuschRxForPdsch=int(pdsch),
        alg=struct(enableEarlyHarq=int(early_harq)),
        genTV=struct(enable=1, cuPHY=1, slotIdx=[0], idx=0),
    )
    pdus = [struct(puschPduIdx=1, pdschPduIdx=1) for _ in range(5)]
    result = receiver._det_pusch(
        pdus,
        struct(SimCtrl=control),
        struct(idxSlotInFrame=0),
        object(),
        object(),
        [],
        [],
        [],
        object(),
        data_reference_symbols=tuple(range(5)),
    )
    assert observed_references == [(4, 1), (0, 3)]
    assert control.genTV.idx == 1
    assert result[3] is state
    artifact = captured[0]
    published = [
        artifact[name]
        for name in (
            "PuschParamsList",
            "pusch_payload_list",
            "rxDataList",
            "cbErrList",
            "tbErrList",
            "UciRmSeqLenList",
        )
    ]
    assert all(len(values) == 5 and values[2] is None for values in published)
    assert result[0] is published[1]
    assert result[1] is published[4]
    assert result[2] is published[3]
    assert result[4] is published[2]
    for index in (0, 1, 3, 4):
        assert published[0][index] is params[index]
        assert published[2][index] is rx_data[index]
        assert published[3][index] is cb_errors[index]
        assert published[4][index] == index % 2
        assert published[5][index] is uci[index]
        if pdsch:
            adapted = published[1][index]
            assert adapted.Tb is payloads[index]
            assert adapted.cbErr is cb_errors[index]
            assert adapted.dataEvmSignalEnergy == index + 1
            assert hasattr(adapted, "dmrsEvmSignalEnergy") == early_harq
        else:
            assert published[1][index] is payloads[index]
