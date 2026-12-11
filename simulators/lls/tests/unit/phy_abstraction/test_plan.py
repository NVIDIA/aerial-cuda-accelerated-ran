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

"""Prepared exact-key prediction: numerical parity and replay contracts."""

import gc
import importlib
import math
import weakref
from dataclasses import replace

import pytest
import torch

from aerial_lls.phy_abstraction import CurveBundle, CurveKey
from aerial_lls.runtime import ExecutionPolicy


def _api():
    try:
        return importlib.import_module("aerial_lls.phy_abstraction.plan")
    except ModuleNotFoundError as error:
        if error.name == "aerial_lls.phy_abstraction.plan":
            pytest.fail("prepared PHY abstraction predictor is not implemented")
        raise


def _bundle():
    return CurveBundle.from_document(
        dict(
            schema_version=1,
            kind="py6g-phy-abs-awgn-curves",
            mcs_table=2,
            estimator=dict(
                name="count-weighted-isotonic-jeffreys", synthetic_points=False
            ),
            curve_count=1,
            curves=[
                dict(
                    key=dict(mcs_table=2, mcs=0, layers=1, base_graph=2, cbs=1000),
                    curve=dict(snr_db=[0.0, 2.0], n_errors=[8, 2], n_trials=[10, 10]),
                    provenance={},
                )
            ],
        )
    )


def _plan(device="cpu", mode="eager", precision="fp64", keys=None):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA predictor test requires an admitted visible GPU")
    key = CurveKey(mcs_table=2, mcs=0, layers=1, base_graph=2, cbs=1000)
    return _api().PhyAbstractionPlan(
        _bundle(),
        keys=keys or ((key, key),),
        beta_linear=((1.0, 1.0),),
        resource_count=4,
        policy=ExecutionPolicy(device=device, mode=mode, precision=precision),
    )


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)]
)
def test_equal_sinr_midpoint_has_hand_derived_cb_and_tb_bler(device):
    # Constant SINR 10**0.1 gives exactly 1 dB. Symmetric logit endpoints
    # (8.5/11, 2.5/11) give CBLER 0.5, and two CBs give TBLER 0.75.
    plan = _plan(device)
    values = torch.full((1, 2, 4), 10**0.1, dtype=torch.float64, device=device)
    result = plan.run(_api().PhyAbstractionInputs(values))
    assert torch.allclose(
        result.effective_sinr,
        torch.full((1, 2), 10**0.1, dtype=torch.float64, device=device),
        atol=1e-12,
        rtol=1e-12,
    )
    assert result.cb_bler[0].tolist() == pytest.approx([0.5, 0.5])
    assert result.tb_bler.tolist() == pytest.approx([0.75])
    assert result.supported.tolist() == [True]


@pytest.mark.parametrize("value", [0.0, 10.0, -1.0, math.nan, math.inf])
def test_invalid_or_outside_measured_support_returns_mask_not_a_tail(value):
    plan = _plan()
    result = plan.run(
        _api().PhyAbstractionInputs(torch.full((1, 2, 4), value, dtype=torch.float64))
    )
    assert result.supported.tolist() == [False]
    assert torch.isnan(result.tb_bler).all()


def test_missing_exact_key_marks_whole_transport_unsupported():
    plan = _plan(
        keys=(
            (
                CurveKey(mcs_table=2, mcs=0, layers=1, base_graph=2, cbs=1000),
                CurveKey(mcs_table=2, mcs=0, layers=1, base_graph=2, cbs=1001),
            ),
        )
    )
    result = plan.run(
        _api().PhyAbstractionInputs(torch.ones((1, 2, 4), dtype=torch.float64))
    )
    assert result.supported.tolist() == [False]
    assert torch.isnan(result.cb_bler[0, 1])
    assert torch.isnan(result.tb_bler[0])


def test_unselected_dense_curve_does_not_increase_prediction_workspace():
    bundle = _bundle()
    key, curve = next(iter(bundle.curves.items()))
    unused = CurveKey(mcs_table=2, mcs=0, layers=1, base_graph=2, cbs=1001)
    dense = replace(
        curve,
        key=unused,
        snr_db=tuple(range(10000)),
        n_errors=(8,) * 10000,
        n_trials=(10,) * 10000,
        bler=(8.5 / 11.0,) * 10000,
    )
    plans = [
        _api()
        .PhyAbstractionPlan(
            bank,
            keys=((key,),),
            beta_linear=((1.0,),),
            resource_count=4,
            policy=ExecutionPolicy(device="cpu", mode="eager"),
        )
        .prepare()
        for bank in (
            bundle,
            CurveBundle({key: curve, unused: dense}, bundle.metadata),
        )
    ]
    try:
        assert plans[0].workspace.allocated_bytes == plans[1].workspace.allocated_bytes
        inputs = _api().PhyAbstractionInputs(torch.ones((1, 1, 4), dtype=torch.float64))
        assert (
            plans[0].run(inputs).tb_bler.tolist()
            == plans[1].run(inputs).tb_bler.tolist()
        )
    finally:
        for plan in plans:
            plan.close()


def test_nonuniform_eesm_uses_linear_units_and_each_code_block():
    # beta=1: -log((exp(-1)+exp(-2))/2)=1.3798854930417224.
    plan = _plan()
    values = torch.tensor(
        [[[1.0, 2.0, 1.0, 2.0], [1.0, 1.0, 1.0, 1.0]]], dtype=torch.float64
    )
    result = plan.run(_api().PhyAbstractionInputs(values))
    assert result.effective_sinr[0].tolist() == pytest.approx([1.3798854930417224, 1.0])
    assert result.cb_bler[0, 1].item() == pytest.approx(8.5 / 11.0)
    assert result.tb_bler.item() == pytest.approx(
        1 - (1 - result.cb_bler[0, 0].item()) * (1 - 8.5 / 11.0)
    )


@pytest.mark.parametrize("db,want", [(0.0, 8.5 / 11.0), (2.0, 2.5 / 11.0)])
def test_measured_endpoints_are_selectable_without_tail_extension(db, want):
    values = torch.full((1, 2, 4), 10 ** (db / 10.0), dtype=torch.float64)
    result = _plan().run(_api().PhyAbstractionInputs(values))
    assert result.supported.tolist() == [True]
    assert result.cb_bler[0].tolist() == pytest.approx([want, want])


@pytest.mark.parametrize("beta", [True, 0.0, -1.0, math.inf, math.nan])
def test_invalid_prepared_beta_cannot_claim_prediction(beta):
    key = CurveKey(mcs_table=2, mcs=0, layers=1, base_graph=2, cbs=1000)
    with pytest.raises((ValueError, TypeError)):
        _api().PhyAbstractionPlan(
            _bundle(),
            keys=((key,),),
            beta_linear=((beta,),),
            resource_count=4,
            policy=ExecutionPolicy(device="cpu", mode="eager"),
        )


@pytest.mark.parametrize(
    "shape,dtype",
    [
        ((1, 2, 3), torch.float64),
        ((2, 2, 4), torch.float64),
        ((1, 2, 4), torch.float32),
    ],
)
def test_changed_signature_rejects_before_numerical_execution(shape, dtype):
    plan = _plan().prepare()
    with pytest.raises(ValueError):
        plan.run(_api().PhyAbstractionInputs(torch.ones(shape, dtype=dtype)))


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_graph_replay_changes_values_without_recapture_or_storage_change(precision):
    api = _api()
    graph = _plan("cuda:0", "graph", precision)
    eager = _plan("cuda:0", "eager", precision)
    dtype = torch.float64 if precision == "fp64" else torch.float32
    values = torch.ones((1, 2, 4), dtype=dtype, device="cuda:0")
    inputs = api.PhyAbstractionInputs(values)
    graph.pre_capture(inputs)
    graph.seal()
    first = graph.run(inputs)
    pointers = tuple(
        t.data_ptr()
        for t in (first.effective_sinr, first.cb_bler, first.tb_bler, first.supported)
    )
    before = graph.telemetry.snapshot().counters.copy()
    values.fill_(10**0.1)
    actual = graph.run(inputs)
    expected = eager.run(inputs)
    torch.cuda.synchronize()
    for name in ("effective_sinr", "cb_bler", "tb_bler"):
        assert torch.allclose(
            getattr(actual, name),
            getattr(expected, name),
            atol=1e-6 if precision == "fp32" else 1e-12,
            rtol=1e-6 if precision == "fp32" else 1e-12,
        )
    assert actual.tb_bler.item() == pytest.approx(0.75, abs=1e-6)
    assert pointers == tuple(
        t.data_ptr()
        for t in (
            actual.effective_sinr,
            actual.cb_bler,
            actual.tb_bler,
            actual.supported,
        )
    )
    after = graph.telemetry.snapshot().counters
    for name in (
        "graph_capture_count",
        "workspace_allocation_count",
        "explicit_synchronization_count",
    ):
        assert after.get(name, 0) == before.get(name, 0)
    with pytest.raises(ValueError):
        graph.run(api.PhyAbstractionInputs(values.cpu()))


def test_sealed_eager_numerics_do_not_allocate_or_read_scalar_to_host():
    plan = _plan()
    inputs = _api().PhyAbstractionInputs(
        torch.full((1, 2, 4), 10**0.1, dtype=torch.float64)
    )
    plan.warmup(inputs)
    plan.seal()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU],
        profile_memory=True,
        acc_events=True,
    ) as trace:
        result = plan.run(inputs)
    forbidden = {
        "aten::_local_scalar_dense",
        "aten::item",
        "aten::empty",
        "aten::empty_like",
        "aten::empty_strided",
        "aten::resize_",
    }
    events = trace.events()
    assert not forbidden.intersection(event.name for event in events)
    assert not any(event.cpu_memory_usage > 0 for event in events)
    assert result.tb_bler.item() == pytest.approx(0.75)


def test_reset_releases_owned_result_storage_and_can_prepare_again():
    plan = _plan()
    inputs = _api().PhyAbstractionInputs(
        torch.full((1, 2, 4), 10**0.1, dtype=torch.float64)
    )
    result = plan.run(inputs)
    storage = weakref.ref(result.cb_bler)
    del result
    plan.reset()
    gc.collect()
    assert storage() is None, "reset retained plan-owned numerical storage"
    fresh = plan.run(inputs)
    assert fresh.tb_bler.item() == pytest.approx(0.75)


@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["eager", "graph"])
def test_sealed_cuda_path_has_no_device_allocation_or_host_scalar_read(mode):
    plan = _plan("cuda:0", mode)
    inputs = _api().PhyAbstractionInputs(
        torch.full((1, 2, 4), 10**0.1, dtype=torch.float64, device="cuda:0")
    )
    if mode == "graph":
        plan.pre_capture(inputs)
    else:
        plan.warmup(inputs)
    plan.seal()
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ],
        profile_memory=True,
        acc_events=True,
    ) as trace:
        result = plan.run(inputs)
    events = trace.events()
    assert not {"aten::_local_scalar_dense", "aten::item"}.intersection(
        e.name for e in events
    )
    assert not any(e.device_memory_usage > 0 for e in events)
    assert result.tb_bler.item() == pytest.approx(0.75)
