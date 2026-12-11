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

"""Real PUCCH hopping maps retain reference and trace ownership."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from aerial_lls.pucch import transmitter
from aerial_lls.pucch.catalogs.gentv import pucch_gentv_case
from aerial_lls.pucch.tables import load_pucch_tables


@pytest.mark.parametrize("record", [False, True])
@pytest.mark.parametrize("format_type", [0, 1, 2, 3])
def test_mapping_reuses_trace_and_hopping_reference_storage(
    monkeypatch, record, format_type
):
    config = pucch_gentv_case(6001).config
    pdu = replace(
        config.pdus[0],
        format_type=format_type,
        symbol_count=14 if format_type in (1, 3) else 2,
        frequency_hopping=True,
        group_hopping=True,
        prb_start=0,
        second_hop_prb=2,
        prb_size=1,
        harq_bits=2 if format_type in (0, 1) else 4,
        start_symbol=0,
        dtx=0,
    )
    payload = transmitter.PucchPayload(
        sequence1=torch.tensor(
            [0, 1] if format_type in (0, 1) else [0, 1, 0, 1], dtype=torch.uint8
        ),
        sequence2=torch.empty(0, dtype=torch.uint8),
    )
    observed = []
    references = []
    original = getattr(transmitter, f"_map_pucch_format{format_type}_grid")

    def map_grid(**kwargs):
        traces = kwargs["traces"]
        assert traces.enabled is record
        assert traces.data_rows == traces.dmrs_rows == []
        observed.append(traces)
        if format_type == 1:
            references.append(kwargs["references"])
            assert references[0].cyclic_shifts.numel() == pdu.symbol_count
        return original(**kwargs)

    monkeypatch.setattr(transmitter, f"_map_pucch_format{format_type}_grid", map_grid)
    if format_type == 1:
        record_rows = transmitter._record_pucch_tensor_resource_rows

        def record_mapping_rows(**kwargs):
            traces = observed[0]
            assert (
                kwargs["rows"] is traces.data_rows or kwargs["rows"] is traces.dmrs_rows
            )
            assert kwargs["enabled"] is traces.enabled
            return record_rows(**kwargs)

        monkeypatch.setattr(
            transmitter, "_record_pucch_tensor_resource_rows", record_mapping_rows
        )
    output = torch.zeros(
        (config.carrier.subcarriers, 14, config.carrier.ue_antennas),
        dtype=torch.complex128,
    )
    result = transmitter.transmit_pucch(
        pdu,
        config.carrier,
        load_pucch_tables(),
        payload,
        slot_index=0,
        device=torch.device("cpu"),
        dtype=torch.complex128,
        record_resource_elements=record,
        output_grid=output,
    )
    assert result.grid is output
    assert torch.count_nonzero(output) > 0
    assert len(observed) == 1
    traces = observed[0]
    assert result.data_indices.tolist() == [list(row) for row in traces.data_rows]
    assert result.dmrs_indices.tolist() == [list(row) for row in traces.dmrs_rows]
    assert bool(traces.data_rows) is record
    assert bool(traces.dmrs_rows) is (record and format_type != 0)
