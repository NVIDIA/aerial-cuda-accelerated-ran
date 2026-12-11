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

"""TDD sounding prepares UL measurements without changing DL attachment."""

from __future__ import annotations

import math
import weakref
from collections.abc import Iterator
from dataclasses import replace

import pytest
import torch

from aerial_sls import Channel, Csi, Phy, Scene, SimConfig, Simulation
from aerial_sls.channel.model import _compute_attach_fields
from aerial_sls.runtime import RuntimeContext
from aerial_sls.sim_params import SimParams
from aerial_sls.state import init_sim_state

COMPLEX = torch.complex64
REAL = torch.float32

_UL_SHAPES = {
    "range_loss_ul": lambda p: (p.num_cells, p.num_ues),
    "tx_powers_ul": lambda p: (p.num_ues,),
    "r_cov_ul_weak": lambda p: (p.num_cells, p.num_ues),
    "r_cov_ul": lambda p: (p.num_cells,),
}


def _simulation(
    *,
    duplex: str = "TDD",
    direction: str = "dl",
    with_srs: bool = True,
    granularity: str = "subcarrier",
    num_ues_cell: int = 1,
    runtime: RuntimeContext | None = None,
) -> Simulation:
    return Simulation(
        runtime=runtime or RuntimeContext(device="cpu"),
        scene=Scene(
            num_tiers=0,
            num_ues_cell=num_ues_cell,
            bs_ant=(2, 2),
            bs_subarray=(1, 1),
            ue_ant=(1, 1),
        ),
        channel=Channel(
            backend="native" if granularity == "subcarrier" else "gpu3gpp",
            freq_granularity=granularity,
        ),
        phy=Phy(bandwidth_mhz=20),
        csi=(Csi(type="csirs"), Csi(type="srs")) if with_srs else Csi(type="csirs"),
        sim=SimConfig(
            duplex=duplex,
            direction=direction,
            tdd_pattern="DDDSU" if duplex == "TDD" else "",
            num_slots=2,
        ),
    )


def _assert_ul_fields(p: SimParams, fields: dict[str, torch.Tensor]) -> None:
    for name, shape in _UL_SHAPES.items():
        value = fields[name]
        assert value.shape == shape(p)
        assert value.dtype == REAL
        assert torch.isfinite(value).all()
    assert torch.all(fields["r_cov_ul"] >= p.noise_floor_sc_ul)
    assert torch.all(fields["tx_powers_ul"] <= p.max_power_ul)


@pytest.mark.parametrize("granularity", ["subcarrier", "prb", "prbg"])
@pytest.mark.parametrize(
    ("duplex", "direction", "with_srs", "required"),
    [
        ("FDD", "dl", False, False),
        ("FDD", "dl", True, False),
        ("FDD", "ul", True, True),
        ("TDD", "dl", False, False),
        ("TDD", "dl", True, True),
        ("TDD", "ul", True, True),
        ("TDD", "both", True, True),
    ],
)
def test_streamed_attachment_follows_measurement_requirement(
    granularity: str, duplex: str, direction: str, with_srs: bool, required: bool
) -> None:
    p = _simulation(
        duplex=duplex, direction=direction, with_srs=with_srs, granularity=granularity
    ).build_params()
    bins = p.size_fft if granularity == "subcarrier" else p.n_freq
    generator = torch.Generator().manual_seed(19)
    channel = torch.randn(
        p.num_ues, p.num_cells, bins, p.num_rx, p.num_tx, dtype=COMPLEX, generator=generator
    )
    loss = torch.tensor([[-80.0, -90.0, -100.0], [-90.0, -70.0, -90.0], [-100.0, -80.0, -60.0]])
    chunks = [([2], channel[2:]), ([0, 1], channel[:2])]

    fields = _compute_attach_fields(p, chunks, loss, [])
    whole = _compute_attach_fields(p, [(range(p.num_ues), channel)], loss, [])
    dl_params = replace(
        p,
        direction="dl",
        feedback_processes=tuple(
            process for process in p.feedback_processes if process.source != "srs"
        ),
    )
    dl_only = _compute_attach_fields(dl_params, chunks, loss, [])

    for name, value in dl_only.items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(fields[name], value, rtol=0, atol=0)
        elif name == "strong_interferers":
            for actual, expected in zip(fields[name], value, strict=True):
                assert torch.equal(actual, expected)
    if required:
        _assert_ul_fields(p, fields)
        assert torch.equal(fields["range_loss_ul"], loss)
        for name in _UL_SHAPES:
            torch.testing.assert_close(fields[name], whole[name], rtol=0, atol=0)
    else:
        assert not fields.keys() & _UL_SHAPES.keys()


@pytest.mark.parametrize("granularity", ["subcarrier", "prb", "prbg"])
@pytest.mark.parametrize("with_srs", [False, True])
@pytest.mark.parametrize(
    ("real_dtype", "complex_dtype"),
    [(torch.float32, torch.complex64), (torch.float64, torch.complex128)],
)
def test_streamed_attachment_releases_consumed_chunks(
    granularity: str, with_srs: bool, real_dtype: torch.dtype, complex_dtype: torch.dtype
) -> None:
    p = _simulation(
        granularity=granularity,
        with_srs=with_srs,
        num_ues_cell=4,
        runtime=RuntimeContext(device="cpu", dtype=real_dtype),
    ).build_params()
    bins = p.size_fft if granularity == "subcarrier" else p.n_freq
    chunk_refs = []
    live_chunks = []

    def chunks() -> Iterator[tuple[list[int], torch.Tensor]]:
        for start in range(0, p.num_ues, 2):
            chunk = torch.ones(2, p.num_cells, bins, p.num_rx, p.num_tx, dtype=complex_dtype)
            chunk_refs.append(weakref.ref(chunk))
            live_chunks.append(sum(ref() is not None for ref in chunk_refs))
            yield list(range(start, start + 2)), chunk
            del chunk

    fields = _compute_attach_fields(
        p, chunks(), torch.full((p.num_cells, p.num_ues), -80.0, dtype=real_dtype), []
    )

    # The producer may allocate the next chunk before the consumer releases its last one.
    assert max(live_chunks) <= 2, f"retained channel chunks by allocation: {live_chunks}"
    assert all(ref() is None for ref in chunk_refs)
    if with_srs:
        for name, shape in _UL_SHAPES.items():
            assert fields[name].shape == shape(p)
            assert fields[name].dtype == real_dtype
    else:
        assert not fields.keys() & _UL_SHAPES.keys()


@pytest.mark.parametrize(
    ("granularity", "bins", "samples_per_allocation", "first_sample"),
    [("subcarrier", 48, 24, 12), ("prb", 4, 2, 0), ("prbg", 2, 1, 0)],
)
@pytest.mark.parametrize(
    ("real_dtype", "complex_dtype"),
    [(torch.float32, torch.complex64), (torch.float64, torch.complex128)],
)
def test_streamed_ul_measurements_match_analytical_link_budget(
    granularity: str,
    bins: int,
    samples_per_allocation: int,
    first_sample: int,
    real_dtype: torch.dtype,
    complex_dtype: torch.dtype,
) -> None:
    p = replace(
        _simulation(
            granularity=granularity, runtime=RuntimeContext(device="cpu", dtype=real_dtype)
        ).build_params(),
        num_cells=2,
        num_ues=2,
        num_rx=2,
        num_tx=2,
        size_fft=48,
        n_freq=bins,
        subcarrier_inds=torch.arange(48) if granularity == "subcarrier" else torch.arange(12, 60),
        sched_alloc_size=2,
        freq_samples_per_prbg=samples_per_allocation,
        select_strong_interferers=0,
        max_power_ul=10.0,
        pc_p0=0.0,
        pc_alpha=1.0,
        noise_floor_sc_ul=1e-6,
    )
    channel = torch.empty(p.num_ues, p.num_cells, bins, 2, 2, dtype=complex_dtype)
    channel[..., 0, :] = torch.tensor([3j, 9], dtype=complex_dtype)
    channel[..., 1, :] = torch.tensor([2j, 6], dtype=complex_dtype)
    channel[:, :, first_sample : first_sample + samples_per_allocation, 0, :] = torch.tensor(
        [1j, 3], dtype=complex_dtype
    )
    channel[1] *= 2
    loss = torch.tensor([[-20.0, -80.0], [-40.0, -60.0]], dtype=real_dtype)

    fields = _compute_attach_fields(p, [([1], channel[1:]), ([0], channel[:1])], loss, [])

    # UE 0's first-port allocation power is 25 on the FFT grid and 5 on coarse grids.
    expected_tx = torch.tensor([10 * math.log10(5 / 27), 10.0], dtype=real_dtype)
    allocation_gain = 5 if granularity == "subcarrier" else 1
    expected_cov = torch.tensor(
        [(2 * allocation_gain + 1) * 1e-6, allocation_gain / 10800 + 1e-6], dtype=real_dtype
    )
    tolerance = 3e-6 if real_dtype == torch.float32 else 1e-12
    assert fields["serving_cell"].tolist() == [0, 1]
    torch.testing.assert_close(fields["range_loss_ul"], loss, rtol=0, atol=0)
    torch.testing.assert_close(fields["tx_powers_ul"], expected_tx, rtol=tolerance, atol=0)
    torch.testing.assert_close(fields["r_cov_ul"], expected_cov, rtol=tolerance, atol=0)
    assert torch.count_nonzero(fields["r_cov_ul_weak"]) == 0


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
        ),
    ],
)
def test_native_dl_sounding_drop_preserves_geometry_and_payload_direction(device: str) -> None:
    snapshots = []
    for with_srs in (False, True):
        with torch.device(device):
            simulation = _simulation(with_srs=with_srs, runtime=RuntimeContext(device=device))
            simulation.gen_drop(seed=42)
            p = simulation.build_params()
            assert simulation._generator is not None
            snapshots.append((simulation.drop, simulation._generator.get_state()))
            assert simulation.drop is not None
            state = init_sim_state(p, simulation.drop)
        assert state.downlink is not None
        assert state.uplink is None
        if with_srs:
            _assert_ul_fields(p, vars(simulation.drop))
        else:
            assert all(getattr(simulation.drop, name) is None for name in _UL_SHAPES)

    (baseline, baseline_rng), (sounding, sounding_rng) = snapshots
    assert torch.equal(baseline_rng, sounding_rng)
    # Repeated CUDA channel generation can differ by floating-point rounding.
    tolerance = {"rtol": 0, "atol": 0} if device == "cpu" else {}
    for name in (
        "prop_loss",
        "serving_cell",
        "range_loss",
        "coupling_loss",
        "geometry_sinr",
        "geometry_snr",
        "geometry_sir",
        "rsrp_serving",
        "r_cov_weak",
    ):
        torch.testing.assert_close(
            getattr(sounding, name),
            getattr(baseline, name),
            rtol=tolerance.get("rtol"),
            atol=tolerance.get("atol"),
        )
    assert sounding is not None
    assert baseline is not None
    for actual, expected in zip(sounding.H, baseline.H, strict=True):
        torch.testing.assert_close(
            actual, expected, rtol=tolerance.get("rtol"), atol=tolerance.get("atol")
        )
