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

"""Grouped SRS measurements preserve per-UE updates and borrowed storage."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from aerial_lls.interop.matlab.structure import struct
from aerial_lls.srs import cuphy_receiver as receiver


def _array(value, backend):
    values = np.asarray(value)
    if backend == "numpy":
        return values.copy()
    if backend == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    return torch.tensor(values, device=backend)


def _scalar(value, backend):
    return value if backend == "numpy" else _array(value, backend)


def _host(value):
    return (
        value.detach().cpu().numpy()
        if isinstance(value, torch.Tensor)
        else np.asarray(value)
    )


def _databases(backend):
    return [
        struct(
            rbSnrs=_array(np.zeros(24), backend),
            widebandSignalEnergy=_scalar(10.0, backend),
            widebandNoiseEnergy=_scalar(20.0, backend),
            widebandScCorr=_scalar(30.0 + 1j, backend),
            widebandCsCorrUse=_scalar(40.0, backend),
            widebandCsCorrNotUse=_scalar(50.0, backend),
        )
        for _ in range(2)
    ]


def _users_and_group():
    users = [
        struct(nCombScPerPrb=6, nPortsPerComb=ports, nPrbsPerHop=8) for ports in (1, 2)
    ]
    return users, struct(ueIdxs=[1, 0], ueHopIdxs=[1, 0], nUes=2)


@pytest.mark.parametrize("backend", ["numpy", "cpu", "cuda"])
@pytest.mark.parametrize("comb_index", [0, 1])
def test_block_measurements_keep_ue_hop_selection_and_database_ownership(
    backend, comb_index
):
    from aerial_lls.srs._measurements import _SrsMeasurements

    users, group = _users_and_group()
    database = _databases(backend)
    rb_buffers = [db.rbSnrs for db in database]
    energy = np.array([[12.0, 24.0], [24.0, 48.0], [36.0, 72.0], [48.0, 96.0]])
    inputs = dict(
        per_prb_signal_energy=_array(energy, backend),
        noise_energy=_scalar(2.0, backend),
        signal_energy=_array([3.0, 7.0], backend),
        subcarrier_correlation=_array([1.0 + 2j, 3.0 + 4j], backend),
        used_cyclic_shift_energy=_array([11.0, 13.0], backend),
        unused_cyclic_shift_energy=_scalar(17.0, backend),
    )
    measurements = _SrsMeasurements(**inputs)
    input_bytes = {name: _host(value).tobytes() for name, value in inputs.items()}
    accumulate = (
        receiver._accumulate_srs_numpy_block_measurements
        if backend == "numpy"
        else receiver._accumulate_srs_tensor_block_measurements
    )
    accumulate(
        users=users,
        database=database,
        block=struct(nRxAnts=2, blockStartAnt=0, blockStartPrb=6),
        group=group,
        comb_index=comb_index,
        hop_start=4,
        measurements=measurements,
    )
    for local, ue in enumerate((1, 0)):
        db = database[ue]
        assert db.rbSnrs is rb_buffers[ue]
        expected = np.zeros(24)
        if comb_index == 0:
            start = 10 if ue == 1 else 2
            expected[start : start + 4] = 10 * np.log10(
                energy[:, local] / (12 * users[ue].nPortsPerComb) / 2
            )
        np.testing.assert_allclose(_host(db.rbSnrs), expected, rtol=0, atol=1e-12)
        assert _host(db.widebandSignalEnergy) == (13.0 if ue == 1 else 17.0)
        assert _host(db.widebandNoiseEnergy) == 22.0
        assert _host(db.widebandScCorr) == (31.0 + 3j if ue == 1 else 33.0 + 5j)
        assert _host(db.widebandCsCorrUse) == (51.0 if ue == 1 else 53.0)
        assert _host(db.widebandCsCorrNotUse) == 67.0
    for name, value in inputs.items():
        assert getattr(measurements, name) is value
        assert _host(value).tobytes() == input_bytes[name]


@pytest.mark.parametrize("backend", ["cpu", "cuda"])
@pytest.mark.parametrize("contiguous", [False, True])
@pytest.mark.parametrize("first_antenna", [0, 1])
def test_batch_measurements_keep_gapped_prbs_and_accumulate_all_batches(
    backend, contiguous, first_antenna
):
    from aerial_lls.srs._measurements import _SrsBatchLayout, _SrsMeasurements

    users, group = _users_and_group()
    database = _databases(backend)
    rb_buffers = [db.rbSnrs for db in database]
    energy = np.array([[12.0, 24.0], [24.0, 48.0], [36.0, 72.0], [48.0, 96.0]])
    measurements = _SrsMeasurements(
        per_prb_signal_energy=_array(np.stack([energy, 2 * energy]), backend),
        noise_energy=_array([2.0, 4.0], backend),
        signal_energy=_array([[3.0, 7.0], [5.0, 9.0]], backend),
        subcarrier_correlation=_array(
            [[1.0 + 2j, 3.0 + 4j], [5.0 + 6j, 7.0 + 8j]], backend
        ),
        used_cyclic_shift_energy=_array([[11.0, 13.0], [17.0, 19.0]], backend),
        unused_cyclic_shift_energy=_array([23.0, 29.0], backend),
    )
    starts = [4, 8 if contiguous else 12]
    layout = _SrsBatchLayout(
        receive_antenna_count=2,
        prb_starts=starts,
        hop_start_prb=4,
        contiguous_prbs=contiguous,
        batch_size=2,
    )
    receiver._accumulate_srs_batch_measurements(
        users=users,
        database=database,
        group=group,
        comb_index=0,
        first_block=struct(blockStartAnt=first_antenna),
        layout=layout,
        measurements=measurements,
    )
    assert layout.prb_starts is starts
    for local, ue in enumerate((1, 0)):
        db = database[ue]
        assert db.rbSnrs is rb_buffers[ue]
        expected = np.zeros(24)
        if first_antenna == 0:
            for first_prb in starts:
                offset = (8 if ue == 1 else 0) + first_prb - 4
                expected[offset : offset + 4] = 10 * np.log10(
                    energy[:, local] / (12 * users[ue].nPortsPerComb) / 2
                )
        np.testing.assert_allclose(_host(db.rbSnrs), expected, rtol=0, atol=1e-12)
        assert _host(db.widebandSignalEnergy) == (18.0 if ue == 1 else 26.0)
        assert _host(db.widebandNoiseEnergy) == 26.0
        assert _host(db.widebandScCorr) == (36.0 + 9j if ue == 1 else 40.0 + 13j)
        assert _host(db.widebandCsCorrUse) == (68.0 if ue == 1 else 72.0)
        assert _host(db.widebandCsCorrNotUse) == 102.0
