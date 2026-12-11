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

from __future__ import annotations

import importlib.util
import json
import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

_PATH = Path(__file__).parents[1] / "benchmarks" / "_placement.py"
_SPEC = importlib.util.spec_from_file_location("_placement", _PATH)
assert _SPEC is not None and _SPEC.loader is not None
placement = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = placement
_SPEC.loader.exec_module(placement)


def test_backend_arms_preserve_physical_scenario_and_scheduler_policy() -> None:
    for case in placement._CASES.values():
        native = placement._build_simulation(case, "native", "cpu", slots=5, workers=21)
        accelerated = placement._build_simulation(case, "gpu3gpp", "cpu", slots=5, workers=21)
        for block in ("scene", "phy", "csi", "scheduler", "harq", "traffic", "sim", "runtime"):
            assert getattr(native, block) == getattr(accelerated, block)
        assert (
            native.channel.freq_granularity == accelerated.channel.freq_granularity == "subcarrier"
        )
        assert native.channel.release == accelerated.channel.release == 19
        assert native.scene.wrap_around is False
        assert native.scheduler.num_threads == 21
        assert native.scene.num_ues_cell * native.scene.num_cells == case.ues * case.cells
    assert len({(case.cells, case.ues, case.bandwidth) for case in placement._CASES.values()}) == 4


def test_components_reconcile_after_subtracting_nested_work() -> None:
    sample = {
        "gen_drop_seconds": 10.0,
        "run_seconds": 20.0,
        "setup_seconds": 4.0,
        "slots_seconds": 15.0,
        "scheduler_seconds": 3.0,
        "receive_seconds": 10.0,
        "channel_seconds": 2.0,
        "finalization_seconds": 1.0,
        "num_slots": 5,
        "detail": {
            "drop.geometry": 1.0,
            "drop.params": 2.0,
            "drop.channel": 6.0,
            "setup.feedback": 3.0,
            "run.params": 0.5,
            "slot.assembly": 5.0,
            "slot.csi": 1.0,
            "slot.mmse": 1.0,
            "slot.phy": 1.0,
            "slot.harq": 0.5,
            "slot.olla": 0.25,
            "slot.statistics": 0.5,
            "slot.prefetch": 0.25,
            "slot.eligibility": 0.1,
            "slot.traffic": 0.1,
        },
    }
    groups = placement._breakdown(sample)
    assert sum(groups["drop"].values()) == pytest.approx(10.0)
    assert sum(groups["setup"].values()) == pytest.approx(4.0)
    assert sum(groups["slot"].values()) == pytest.approx(15.0)
    assert groups["slot"]["Receiver assembly / covariance"] == 4.0
    assert groups["slot"]["CSI feedback generation"] == 1.0
    assert groups["slot"]["Other receiver work"] == 1.0
    assert groups["slot"]["Other slot control"] == pytest.approx(0.3)


def test_component_accounting_rejects_overlap() -> None:
    with pytest.raises(ValueError, match="exceeds"):
        placement._residual(1.0, [0.8, 0.5], "slot")


def test_representative_uses_one_coherent_median_run() -> None:
    samples = [
        {"status": "ok", "gen_drop_seconds": 2.0, "run_seconds": 8.0, "detail": {"marker": 1}},
        {"status": "ok", "gen_drop_seconds": 4.0, "run_seconds": 8.0, "detail": {"marker": 2}},
        {"status": "ok", "gen_drop_seconds": 8.0, "run_seconds": 8.0, "detail": {"marker": 3}},
    ]
    assert placement._representative(samples) is samples[1]
    assert placement._representative([{"status": "timeout"}]) is None


@pytest.mark.parametrize(("arm", "sync_calls"), [("native-cpu", 0), ("gpu3gpp-cpu", 2)])
def test_cpu_tensor_arm_synchronizes_gpu_channel_work(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], arm: str, sync_calls: int
) -> None:
    calls = []
    monkeypatch.setattr(placement.torch, "set_num_threads", lambda _: None)
    monkeypatch.setattr(placement.torch.cuda, "synchronize", lambda: calls.append("sync"))
    simulation = SimpleNamespace(
        build_params=lambda: SimpleNamespace(num_cells=3, size_fft=512, num_tx=64, num_rx=4)
    )
    monkeypatch.setattr(placement, "_build_simulation", lambda *_a, **_kw: simulation)

    def profile_simulation(
        simulation: SimpleNamespace, *, synchronize: Callable[[], None]
    ) -> SimpleNamespace:
        synchronize()
        synchronize()
        result = {
            "gen_drop_seconds": 1.0,
            "run_seconds": 3.0,
            "setup_seconds": 1.0,
            "slots_seconds": 1.0,
            "scheduler_seconds": 0.1,
            "receive_seconds": 0.2,
            "channel_seconds": 0.1,
            "finalization_seconds": 1.0,
            "num_slots": 5,
        }
        return SimpleNamespace(_asdict=lambda: result)

    args = SimpleNamespace(
        arm=arm, workload="small", slots=5, scheduler_threads=21, torch_threads=1
    )
    placement._run_child(args, profile_simulation)
    assert len(calls) == sync_calls
    assert "PLACEMENT_JSON " in capsys.readouterr().out


@pytest.fixture
def saved_placement_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> SimpleNamespace:
    benchmark_root = tmp_path / "simulator"
    for relative in (
        "benchmarks/_placement.py",
        "benchmarks/bench_slot_breakdown.py",
        "src/aerial_sls/sim.py",
    ):
        source = benchmark_root / relative
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text("# original source\n")
    monkeypatch.setattr(placement, "__file__", str(benchmark_root / "benchmarks/_placement.py"))
    cpu = (
        "Architecture: x86_64\nCPU(s): 48\nModel name: Test CPU\n"
        "Socket(s): 2\nCore(s) per socket: 24\nThread(s) per core: 1\n"
        "CPU(s) scaling MHz: 20%\n"
    )
    gpu = (
        "name, driver_version, memory.total [MiB], memory.used [MiB], utilization.gpu [%]\n"
        "Test GPU, 610.43, 98304 MiB, 3 MiB, 0 %\n"
    )

    def probe(command: list[str], **_kwargs: Any) -> str:
        return {"git": "revision-one\n", "lscpu": cpu, "nvidia-smi": gpu}[command[0]]

    monkeypatch.setattr(placement.subprocess, "check_output", probe)
    monkeypatch.setattr(placement.platform, "platform", lambda: "test-platform")
    monkeypatch.setattr(placement.platform, "node", lambda: "benchmark-host")
    monkeypatch.setattr(placement.torch.cuda, "get_device_name", lambda: "Test GPU")
    monkeypatch.setattr(
        placement,
        "_sample",
        lambda *_args: {
            "status": "ok",
            "gen_drop_seconds": 1.0,
            "run_seconds": 2.0,
            "slots_seconds": 1.0,
            "peak_rss_mib": 1024.0,
            "peak_gpu_mib": 0.0,
        },
    )
    args = SimpleNamespace(
        output=tmp_path / "placement.json",
        resume=False,
        repeats=1,
        slots=5,
        scheduler_threads=21,
        torch_threads=1,
        timeout_seconds=900.0,
        workloads=["small"],
        arms=["native-cpu"],
    )
    placement._run(args, lambda _pid: 0.0)
    args.resume = True
    args.repeats = 2
    return args


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("commit", "another-revision"),
        ("hostname", "another-machine"),
        ("python", "another-python"),
        ("torch", "another-torch"),
        ("cuda", "another-cuda"),
        ("platform", "another-platform"),
        ("gpu", "another-gpu"),
        ("harness_sha256", "another-harness"),
        ("cuda_visible_devices", "another-device"),
        ("cpu_affinity", [-1]),
    ],
)
def test_resume_rejects_incompatible_environment_without_modifying_samples(
    saved_placement_run: SimpleNamespace, field: str, value: str | list[int]
) -> None:
    args = saved_placement_run
    report = json.loads(args.output.read_text())
    report["environment"][field] = value
    args.output.write_text(json.dumps(report))
    before = args.output.read_bytes()
    with pytest.raises(SystemExit, match="Resume"):
        placement._run(args, lambda _pid: 0.0)
    assert args.output.read_bytes() == before


@pytest.mark.parametrize(
    ("field", "before", "after"),
    [
        ("lscpu", "Test CPU", "Different CPU"),
        ("lscpu", "CPU(s): 48", "CPU(s): 24"),
        ("lscpu", "Thread(s) per core: 1", "Thread(s) per core: 2"),
        ("gpu_preflight", "610.43", "611.0"),
        ("gpu_preflight", "98304 MiB", "49152 MiB"),
    ],
)
def test_resume_rejects_changed_cpu_or_gpu_hardware(
    saved_placement_run: SimpleNamespace, field: str, before: str, after: str
) -> None:
    args = saved_placement_run
    report = json.loads(args.output.read_text())
    report["environment"][field] = report["environment"][field].replace(before, after)
    args.output.write_text(json.dumps(report))
    original = args.output.read_bytes()
    with pytest.raises(SystemExit, match="Resume"):
        placement._run(args, lambda _pid: 0.0)
    assert args.output.read_bytes() == original


def test_resume_allows_changed_utilization_and_cpu_frequency(
    saved_placement_run: SimpleNamespace,
) -> None:
    args = saved_placement_run
    report = json.loads(args.output.read_text())
    environment = report["environment"]
    environment["gpu_preflight"] = environment["gpu_preflight"].replace("3 MiB, 0 %", "8 MiB, 1 %")
    environment["lscpu"] = environment["lscpu"].replace("20%", "30%")
    args.output.write_text(json.dumps(report))
    placement._run(args, lambda _pid: 0.0)
    resumed = json.loads(args.output.read_text())
    assert len(resumed["samples"]) == 2
    assert resumed["environment"] == environment


@pytest.mark.parametrize(
    ("relative", "operation"),
    [
        ("benchmarks/_placement.py", "edit"),
        ("benchmarks/bench_slot_breakdown.py", "edit"),
        ("src/aerial_sls/sim.py", "edit"),
        ("src/aerial_sls/new_helper.py", "add"),
        ("src/aerial_sls/sim.py", "delete"),
    ],
)
def test_resume_rejects_changed_working_tree_inputs(
    saved_placement_run: SimpleNamespace, tmp_path: Path, relative: str, operation: str
) -> None:
    """Reject changed profiling inputs before appending or rewriting saved samples.

    Args:
        saved_placement_run: Resumable benchmark with one saved measurement.
        tmp_path: Temporary directory containing the synthetic simulator sources.
        relative: Source path relative to the synthetic simulator root.
        operation: Source mutation: edit, add, or delete.
    """
    args = saved_placement_run
    source = tmp_path / "simulator" / relative
    if operation == "delete":
        source.unlink()
    else:
        source.write_text("# changed source\n")
    original = args.output.read_bytes()
    with pytest.raises(SystemExit, match="Resume.*harness_sha256"):
        placement._run(args, lambda _pid: 0.0)
    assert args.output.read_bytes() == original
