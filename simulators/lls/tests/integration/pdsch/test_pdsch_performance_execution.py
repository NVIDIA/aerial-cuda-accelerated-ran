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

"""Executor-selection contracts for PDSCH performance simulation."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from aerial_lls.interop.matlab.structure import struct


def test_pdsch_performance_reuses_srs_only_before_refresh() -> None:
    from aerial_lls.sim.runsim.uplink_receiver import _reuse_performance_srs_state

    output = object()
    state = struct(slotCnt=19, srsOutput=output)
    phy = struct(srsState=struct(rnti_7=state))
    pdu = struct(RNTI=7)
    control = struct(
        performanceSrsStateReuse=1,
        enableSrsState=1,
        checkSrsHestErr=0,
        nSlotSrsUpdate=20,
        genTV=struct(enable=0),
    )

    assert _reuse_performance_srs_state(phy, [pdu], control)
    assert pdu.srsOutput is output
    assert state.slotCnt == 20
    assert not _reuse_performance_srs_state(phy, [pdu], control)
    assert state.slotCnt == 20
    state.slotCnt = 19
    control.genTV.enable = 1
    assert not _reuse_performance_srs_state(phy, [pdu], control)
    assert state.slotCnt == 19
    control.genTV.enable = 0
    other_state = struct(slotCnt=20, srsOutput=object())
    phy.srsState.rnti_8 = other_state
    assert not _reuse_performance_srs_state(phy, [pdu, struct(RNTI=8)], control)
    assert state.slotCnt == 19
    assert other_state.slotCnt == 20


def test_pdsch_sweep_releases_numerical_point_before_next_snr(
    monkeypatch,
) -> None:
    from aerial_lls.pdsch import performance

    released: list[int] = []
    executed = 0

    class NumericalResult:
        def __init__(self, index: int) -> None:
            self.index = index

        def __del__(self) -> None:
            released.append(self.index)

    def execute(_system, *, telemetry_observer=None):
        nonlocal executed
        del telemetry_observer
        if executed:
            assert released == [executed - 1]
        result = NumericalResult(executed)
        executed += 1
        return result

    monkeypatch.setattr(
        performance,
        "system_for_snr_offset",
        lambda _template, _row, offset: SimpleNamespace(offset=offset),
    )
    monkeypatch.setattr(performance, "execute_performance_system", execute)
    template = SimpleNamespace(SimCtrl=SimpleNamespace(enableUlDlCoSim=0))

    points = performance.run_pdsch_performance_sweep(
        template,
        (3704, None, None, None, -3.0),
        (0.0, -0.25),
        point_projector=lambda raw: (
            raw.offset_db,
            raw.result.index,
        ),
    )

    assert points == ((0.0, 0), (-0.25, 1))
    assert released == [0, 1]


def test_pdsch_regression_points_are_host_only(monkeypatch) -> None:
    from aerial_lls.pdsch.catalogs import performance as catalog

    numerical_results: list[object] = []

    def run_sweep(
        _template,
        _row,
        offsets,
        *,
        telemetry_observer=None,
        point_projector=None,
    ):
        del telemetry_observer
        assert point_projector is not None
        projected = []
        for offset in offsets:
            completed = struct(
                Chan=[struct(SNR=-6.0 + offset)],
                SimCtrl=struct(
                    results=struct(
                        pdsch=[
                            struct(cbCnt=12, cbErrorCnt=2, tbCnt=10, tbErrorCnt=1),
                            struct(cbCnt=24, cbErrorCnt=6, tbCnt=20, tbErrorCnt=8),
                        ]
                    )
                ),
            )
            numerical = SimpleNamespace(SysPar=completed)
            numerical_results.append(numerical)
            projected.append(
                point_projector(
                    SimpleNamespace(
                        offset_db=offset,
                        result=numerical,
                    )
                )
            )
        return tuple(projected)

    monkeypatch.setattr(
        catalog,
        "RuntimeConfig",
        SimpleNamespace(
            create=lambda **_kwargs: SimpleNamespace(activated=nullcontext)
        ),
    )
    monkeypatch.setattr(
        catalog,
        "build_performance_system",
        lambda _row, *, frames: SimpleNamespace(frames=frames),
    )
    monkeypatch.setattr(catalog, "run_pdsch_performance_sweep", run_sweep)

    result = catalog.pdsch_performance_case(3704).run(
        frames=2,
        snr_offsets_db=(0.0, -0.25),
        regression_mode=True,
    )

    assert len(result.points) == 2
    for offset, point in zip((0.0, -0.25), result.points, strict=True):
        assert point.snr_offset_db == offset
        assert point.snr_db == -6.0 + offset
        assert (point.code_blocks, point.code_block_errors) == (36, 8)
        assert (point.transport_blocks, point.transport_block_errors) == (
            30,
            9,
        )
        assert point.per_user_transport_blocks == (10, 20)
        assert point.per_user_transport_block_errors == (1, 8)
        assert point.accepted is None


def test_pdsch_mmimo_tber_target_is_strict_including_40_db_rows() -> None:
    from aerial_lls.pdsch.catalogs.performance import pdsch_performance_case

    calibrated = pdsch_performance_case(3701)
    excluded = pdsch_performance_case(3723)
    ordinary = pdsch_performance_case(3001)

    assert calibrated.maximum_tber == 0.5
    assert calibrated.accepts_tber(0.499)
    assert not calibrated.accepts_tber(0.5)
    assert excluded.row.required_snr_db == 40.0
    assert excluded.maximum_tber == 0.5
    assert excluded.accepts_tber(0.499)
    assert not excluded.accepts_tber(0.5)
    assert ordinary.maximum_tber == 0.5
    assert ordinary.accepts_tber(0.5)


def test_pdsch_cli_uses_the_same_strict_mmimo_boundary() -> None:
    from aerial_lls.regression.applications.performance.testPerformance_pdsch import (
        _pdsch_tber_failed,
    )

    assert not _pdsch_tber_failed([3701, None, None, None, -7.2], [0.499])
    assert _pdsch_tber_failed([3701, None, None, None, -7.2], [0.5])
    assert not _pdsch_tber_failed([3723, None, None, None, 40.0], [0.499])
    assert _pdsch_tber_failed([3723, None, None, None, 40.0], [0.5])


def test_retained_srs_state_owns_channel_estimate_storage() -> None:
    from aerial_lls.sim.runsim.uplink_receiver import _snapshot_srs_state_output

    output = struct(
        Hest=torch.arange(8).reshape(2, 2, 2),
        HestPhysical=torch.arange(8).reshape(2, 2, 2).clone(),
        widebandSnr=1.0,
    )
    snapshot = _snapshot_srs_state_output(output)

    output.Hest.add_(10)
    output.HestPhysical.add_(20)
    assert torch.equal(snapshot.Hest, torch.arange(8).reshape(2, 2, 2))
    assert torch.equal(snapshot.HestPhysical, torch.arange(8).reshape(2, 2, 2))
    assert snapshot.widebandSnr == output.widebandSnr


def test_pdsch_zero_forcing_supports_prg_batches() -> None:
    from aerial_lls.pdsch.dlTxBf import _zf_torch

    generator = torch.Generator().manual_seed(7)
    channel = torch.complex(
        torch.randn((5, 8, 2), generator=generator),
        torch.randn((5, 8, 2), generator=generator),
    )
    expected = torch.stack([_zf_torch(value) for value in channel])

    assert torch.allclose(_zf_torch(channel), expected, rtol=2e-5, atol=2e-6)


def test_pdsch_zero_forcing_handles_rank_deficient_srs_prg() -> None:
    from aerial_lls.pdsch.dlTxBf import _zf_torch

    channel = torch.zeros((2, 8, 2), dtype=torch.complex64)
    channel[0, :, 0] = 1
    channel[1, :, 0] = 2

    weights = _zf_torch(channel)

    assert torch.isfinite(weights).all()
    torch.testing.assert_close(weights, torch.linalg.pinv(channel))


@pytest.mark.parametrize("known_channel", [False, True])
def test_mmimo_pdsch_commits_every_slot_through_session(
    monkeypatch: pytest.MonkeyPatch,
    known_channel: bool,
) -> None:
    from aerial_lls.pdsch import performance

    expected = SimpleNamespace(SysPar=object())
    topology = object()
    resolved = SimpleNamespace(
        signature_sha256="signature",
        numerology=1,
        logical_slot_count=2,
        ue_count=2,
        topology=topology,
    )
    captured: dict[str, object] = {}
    prepared_campaign = object()

    class Workflow:
        def __init__(self, **arguments):
            captured["workflow"] = arguments

    class Session:
        def __init__(self, policy, **arguments):
            captured["policy"] = policy
            captured["session"] = arguments

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

    monkeypatch.setattr(
        performance,
        "RuntimeConfig",
        SimpleNamespace(
            create=lambda **_arguments: SimpleNamespace(
                device="cpu",
                fidelity="exact",
                precision="fp64",
                noise_backend="threefry",
                torch_threads=1,
            )
        ),
    )
    monkeypatch.setattr(
        performance,
        "resolve_runsim_configuration",
        lambda value, *, source: resolved,
    )
    monkeypatch.setattr(performance, "RunSimWorkflow", Workflow)
    monkeypatch.setattr(performance, "SimulationSession", Session)
    monkeypatch.setattr(
        performance,
        "prepare_runsim_campaign",
        lambda session, workflow, *, reusable: (
            captured.update(prepared=(session, workflow), reusable=reusable)
            or prepared_campaign
        ),
    )
    monkeypatch.setattr(
        performance,
        "execute_prepared_runsim_campaign",
        lambda session, prepared: (
            captured.update(executed=(session, prepared))
            or SimpleNamespace(accepted=SimpleNamespace(raw=expected))
        ),
    )
    monkeypatch.setattr(
        performance,
        "prepare_native_downlink",
        lambda _system: (_ for _ in ()).throw(
            AssertionError("downlink-only executor selected for co-simulation")
        ),
    )
    system = struct(
        SimCtrl=struct(
            N_UE=2,
            enableUlDlCoSim=1,
            BfKnownChannel=int(known_channel),
            checkSrsHestErr=1,
            alg=struct(srs_chEst_alg_selector=1),
        )
    )

    result = performance.execute_performance_system(system)

    assert result is expected
    assert system.SimCtrl.checkSrsHestErr == int(known_channel)
    assert int(getattr(system.SimCtrl, "performanceSrsStateReuse", 0)) == int(
        not known_channel
    )
    assert captured["workflow"] == {
        "configuration": resolved,
        "signature_key": "signature",
        "numerology": 1,
        "logical_slot_count": 2,
        "ue_count": 2,
    }
    assert captured["session"]["topology"] is topology
    assert len(captured["session"]["channel_drivers"]) == 1
    assert captured["session"]["rng_shadow_validation"] is False
    assert captured["reusable"] is False
    assert captured["prepared"][0] is captured["executed"][0]
    assert captured["executed"][1] is prepared_campaign


def test_ordinary_pdsch_keeps_downlink_only_executor(monkeypatch) -> None:
    from aerial_lls.pdsch import performance

    expected = SimpleNamespace(SysPar=object())
    state = object()
    monkeypatch.setattr(performance, "prepare_native_downlink", lambda system: state)
    monkeypatch.setattr(
        performance,
        "execute_native_downlink",
        lambda prepared, owners: expected,
    )
    monkeypatch.setattr(
        performance,
        "SimulationSession",
        lambda *_args: (_ for _ in ()).throw(
            AssertionError("bidirectional executor selected for ordinary PDSCH")
        ),
    )
    system = struct(SimCtrl=struct(N_UE=1, enableUlDlCoSim=0))

    assert performance.execute_performance_system(system) is expected


def test_pdsch_pusch_receiver_resolves_allocated_subcarriers() -> None:
    from aerial_lls.sim.slots import pdsch_pusch_receiver

    params = SimpleNamespace(startPrb=5, nPrb=3)

    np.testing.assert_array_equal(
        pdsch_pusch_receiver._allocated_sc_indices(params),
        np.arange(48, 84),
    )


def test_pdsch_worker_activates_explicit_parent_runtime(monkeypatch) -> None:
    import aerial_lls.regression.applications.performance.testPerformance_pdsch as performance

    captured = []
    expected = (1, 0, None)

    class Runtime:
        def activated(self):
            class Activation:
                def __enter__(self):
                    captured.append("activated")

                def __exit__(self, *_args):
                    return None

            return Activation()

    def create(**arguments):
        captured.append(arguments)
        return Runtime()

    monkeypatch.setattr(
        performance,
        "RuntimeConfig",
        SimpleNamespace(create=create),
    )
    monkeypatch.setattr(performance, "worker_device", lambda _default: "cuda:7")
    monkeypatch.setattr(
        performance,
        "testPerformance_pdsch",
        lambda *_args, **_kwargs: expected,
    )

    result = performance._run_pdsch_performance_case(
        case=3702,
        snr_offsets=(0.0,),
        nframe=1,
        test_mode=7,
        rel_num=10000,
        worker_runtime={
            "device": "cuda:4",
            "fidelity": "fast",
            "precision": "fp32",
            "noise_backend": "torch",
            "torch_threads": 1,
        },
    )

    assert result is expected
    assert captured == [
        {
            "device": "cuda:7",
            "fidelity": "fast",
            "precision": "fp32",
            "noise_backend": "torch",
            "torch_threads": 1,
            "workload": "performance",
        },
        "activated",
    ]


def test_non_prach_clean_ofdm_reuses_phy_state(monkeypatch) -> None:
    from aerial_lls.sim.runsim import uplink_receiver

    phy = SimpleNamespace(
        Config=SimpleNamespace(
            prachSlotInfo=SimpleNamespace(isPrachSlotInFrame=0),
        )
    )
    mac = SimpleNamespace(
        Config=SimpleNamespace(
            SimCtrl=SimpleNamespace(timeDomainSim=1),
            prachSlotInfo=phy.Config.prachSlotInfo,
        )
    )
    gnb = SimpleNamespace(Mac=mac, Phy=phy)
    observed = []

    monkeypatch.setattr(
        uplink_receiver,
        "gNbUlMacSendPduToPhy",
        lambda value: ([], value),
    )

    def ofdm(value, samples, _slot_info):
        observed.append(value)
        return samples, [], value

    monkeypatch.setattr(uplink_receiver, "gNbUlGenFreqDomainSig", ofdm)
    monkeypatch.setattr(
        uplink_receiver,
        "gNbUlPhyDetSig",
        lambda current_mac, current_phy, pdus, *_samples, **_kwargs: (
            current_mac,
            current_phy,
            pdus,
        ),
    )

    uplink_receiver.gNBreceiver(
        gNB=gnb,
        rxSamp="raw",
        rxSamp_prach=[],
        rxSamp_noNoise="clean",
        rxSamp_prach_noNoise=[],
    )

    assert observed == [phy, phy]
