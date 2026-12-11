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

"""Contract tests for the LLS unified regression CLI."""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path

import pytest

import aerial_lls.regression.runRegression as regression
import aerial_lls.test.runRegression as regression_cli
from aerial_lls.regression import parallel_cases
from aerial_lls.regression.regression_profile import coverage_profile
from aerial_lls.regression.runsim_regression import (
    _cleanup_generated_runsim_files,
    runsim_profile,
)
from tests._paths import PROJECT_ROOT


def test_summary_separates_channel_phase_and_command_wall_times(
    capsys: pytest.CaptureFixture[str],
) -> None:
    regression._print_summary(
        regression.RegressionResult(
            level=3,
            requested_channels=("pusch",),
            requested_mode="all",
            stages=(
                regression.StageResult(
                    channel="pusch",
                    mode="performance",
                    status="PASS",
                    elapsed_seconds=4.0,
                    details="wall_items=2 numerical_max=2.000s",
                ),
            ),
            elapsed_seconds=6.0,
            phase_timings=(
                regression.PhaseTiming(
                    name="performance",
                    elapsed_seconds=5.0,
                    scheduler_seconds=4.5,
                    details="items=2",
                ),
            ),
        )
    )

    output = capsys.readouterr().out
    assert "Wall span (s)" in output
    assert "Phase wall-time summary:" in output
    assert "performance" in output
    assert "5.0            4.5  items=2" in output
    assert "Total elapsed time: 6.0 s" in output


def test_bfw_summary_prefers_dependency_failure_to_fail_fast_cancellation() -> None:
    from aerial_lls.regression import runregression_gentv as gentv_module

    def work(identity: str, stage: str, status: str, error: str) -> object:
        return argparse.Namespace(
            identity=identity,
            stage=stage,
            channel="bfw",
            status=status,
            error=error,
            output="",
            observations=(),
            runtime_seconds=0.0,
            timing=None,
        )

    summary = gentv_module.project_runregression_gentv(
        argparse.Namespace(requested_channels=("bfw",), requested_modes=("gentv",)),
        argparse.Namespace(
            work=(
                work(
                    identity="bfw:9236",
                    stage="bfw",
                    status="CANCELLED",
                    error="campaign fail-fast policy",
                ),
                work(
                    identity="bfw:9237",
                    stage="bfw-dependency",
                    status="FAIL",
                    error="gentv-artifact: OSError: dependency write failed",
                ),
            )
        ),
    )[0]

    assert summary.status == "FAIL"
    assert summary.details.index("bfw:9237") < summary.details.index("bfw:9236")


def test_recycle_active_case_pool_shuts_down_and_detaches_executor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shutdowns: list[bool] = []

    class Executor:
        def shutdown(self, *, wait: bool) -> None:
            shutdowns.append(wait)

    monkeypatch.setattr(parallel_cases, "_ACTIVE_EXECUTOR", Executor())
    monkeypatch.setattr(parallel_cases, "_ACTIVE_WORKERS", 4)

    assert parallel_cases.recycle_active_case_pool()
    assert parallel_cases._ACTIVE_EXECUTOR is None
    assert parallel_cases._ACTIVE_WORKERS == 0
    assert shutdowns == [True]
    assert not parallel_cases.recycle_active_case_pool()


def test_memory_aware_pool_waits_for_busy_admissible_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A transient miss on idle workers must not abort queued GPU work."""

    executors = (ThreadPoolExecutor(1), ThreadPoolExecutor(1))

    class Scheduler:
        def reserve(self, work, *, eligible_worker_ids):
            if work.work_id == "epoch-1-call-2":
                if "gpu-worker-0" not in eligible_worker_ids:
                    raise MemoryError("wait for compatible in-flight context")
                selected = "gpu-worker-0"
            else:
                selected = min(eligible_worker_ids)
            return argparse.Namespace(worker=argparse.Namespace(worker_id=selected))

        def complete(self, _work_id, _usage) -> None:
            return None

    pool = object.__new__(parallel_cases._MemoryAwareCasePool)
    pool._executors = executors
    pool._executor_by_worker = {
        "gpu-worker-0": executors[0],
        "gpu-worker-1": executors[1],
    }
    pool._scheduler = Scheduler()
    pool._estimate = lambda _call, *, work_id: argparse.Namespace(work_id=work_id)
    monkeypatch.setattr(
        parallel_cases,
        "_run_with_resource_usage",
        lambda function, payload: (function(payload), None),
    )

    def work(payload):
        call, _epoch = payload
        if call == "slow-compatible":
            time.sleep(0.05)
        return call

    try:
        completed = list(
            pool.map_unordered(
                work,
                (("slow-compatible", 1), ("fast-incompatible", 1), ("queued", 1)),
            )
        )
    finally:
        pool.shutdown()

    assert sorted(completed) == [
        (0, "slow-compatible"),
        (1, "fast-incompatible"),
        (2, "queued"),
    ]


@pytest.mark.parametrize("resource_class", ("runsim", "ulmix", "bfw"))
def test_memory_aware_pool_limits_cold_composite_device_concurrency(
    resource_class: str,
) -> None:
    pool = object.__new__(parallel_cases._MemoryAwareCasePool)
    pool._cache_bytes = 1024 * 1024 * 1024
    item = argparse.Namespace(
        affinity_key=f"{resource_class}:508",
        resource_class=resource_class,
        kind="gentv",
        adapter=argparse.Namespace(name=f"gentv-{resource_class}"),
    )

    estimate = pool._estimate(
        (
            "aerial_lls.regression.campaign",
            "_execute_campaign_item",
            (item,),
            {},
        ),
        work_id=f"{resource_class}:508",
    )

    assert estimate.resident_bytes == 1024 * 1024 * 1024
    assert estimate.peak_scratch_bytes == 10 * 1024 * 1024 * 1024


def test_reused_pool_resets_process_global_rng_once_per_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resets: list[tuple[int, str | None]] = []

    monkeypatch.setattr(
        "aerial_lls.interop.matlab.payload.reset_matlab_global_rng",
        lambda seed, *, generator=None: resets.append((seed, generator)),
    )
    monkeypatch.setattr(parallel_cases, "_WORKER_EPOCH", None)
    call = ("builtins", "len", ([1, 2],), {})

    assert parallel_cases._run_epoch_case_call((call, 7)) == (2, "")
    assert parallel_cases._run_epoch_case_call((call, 7)) == (2, "")
    assert parallel_cases._run_epoch_case_call((call, 8)) == (2, "")
    assert resets == [(0, "twister"), (0, "twister")]


def test_parent_cuda_cleanup_applies_to_original_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    events: list[str] = []
    monkeypatch.setattr(regression.gc, "collect", lambda: events.append("gc"))
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "device", lambda _device: nullcontext())
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("empty-cache"))

    regression._release_parent_cuda_memory(
        argparse.Namespace(device="cuda:0", backend="original")
    )

    assert events == ["gc", "empty-cache"]


def test_worker_cuda_cleanup_applies_to_original_backend_at_high_water(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    events: list[str] = []
    monkeypatch.setattr(
        parallel_cases,
        "_WORKER_RUNTIME",
        argparse.Namespace(device="cuda:0", backend="original", plan_cache_mib=1),
    )
    monkeypatch.setattr(parallel_cases, "_WORKER_DEVICE", "cuda:0")
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _device: argparse.Namespace(total_memory=12 * 1024 * 1024),
    )
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _device: 5 * 1024 * 1024)
    monkeypatch.setattr(parallel_cases.gc, "collect", lambda: events.append("gc"))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("empty-cache"))

    parallel_cases._release_inactive_cuda_memory()

    assert events == ["gc", "empty-cache"]


def test_worker_cuda_cleanup_scales_with_context_density(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    events: list[str] = []
    monkeypatch.setattr(
        parallel_cases,
        "_WORKER_RUNTIME",
        argparse.Namespace(device="cuda:0", backend="original", plan_cache_mib=0),
    )
    monkeypatch.setattr(parallel_cases, "_WORKER_DEVICE", "cuda:0")
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _device: argparse.Namespace(total_memory=12 * 1024 * 1024),
    )
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _device: 3584 * 1024)
    monkeypatch.setattr(parallel_cases.gc, "collect", lambda: events.append("gc"))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("empty-cache"))

    monkeypatch.setattr(parallel_cases, "_WORKER_CONTEXTS_PER_GPU", 1)
    parallel_cases._release_inactive_cuda_memory()
    assert events == []

    monkeypatch.setattr(parallel_cases, "_WORKER_CONTEXTS_PER_GPU", 2)
    parallel_cases._release_inactive_cuda_memory()
    assert events == ["gc", "empty-cache"]


def _passing_ordinary_results(payloads, workers, *, native_threads):
    del workers, native_threads
    results = []
    for payload in payloads:
        case_id = payload[2][0]
        point = argparse.Namespace(
            case_id=case_id,
            csi1_ber=0.0,
            csi2_ber=0.0,
            tber=0.0,
            cfo_error_hz=0.0,
            timing_error_microseconds=0.0,
            sinr_error_db=0.0,
            post_eq_sinr_error_db=0.0,
        )
        results.append((((point,), 1.0, 2.0), ""))
    return results


def test_profiles_preserve_matlab_level_order_and_selections() -> None:
    smoke = coverage_profile(3)
    daily = coverage_profile(2)
    compact = coverage_profile(1)
    full = coverage_profile(0)
    assert smoke.name == "representative smoke coverage"
    assert smoke.tv["pusch"] == (7201, 7293, 7324, 7501, 7868)
    assert smoke.perf.pusch == ((0, 7001), (10, 7912), (0, 7992))
    assert 7950 in daily.tv["pusch"]
    assert set(compact.tv.values()) == {"compact"}
    assert set(full.tv.values()) == {"full"}
    assert all(selection == "compact" for _, selection in compact.perf.pusch[:-1])
    assert all(selection == "full" for _, selection in full.perf.pusch[:-1])
    assert all(selection == "compact" for _, _, selection in compact.perf.pucch)
    assert all(selection == "full" for _, _, selection in full.perf.pucch)
    assert compact.perf.prach == ((1, "compact"), (0, "compact"))
    assert full.perf.prach == ((1, "full"), (0, "full"))
    assert compact.perf.srs == (("AWGN", "compact"),)
    assert full.perf.srs == (("AWGN", "full"),)
    assert full.perf.pusch[-1] == compact.perf.pusch[-1]
    assert full.perf.pusch_bler == compact.perf.pusch_bler
    assert full.perf.mmimo == compact.perf.mmimo
    assert regression_cli._parser().parse_args(["--level", "0"]).level == 0


def test_level1_compact_srs_performance_matches_matlab_selection() -> None:
    from aerial_lls.regression.applications.performance.testPerformance_srs import (
        _parse,
    )
    from aerial_lls.regression.runregression_performance import _normal_tasks

    assert len(_parse("compact")) == 54
    assert len(_normal_tasks(coverage_profile(1), frozenset({"srs"}))) == 54
    assert regression._performance_available(coverage_profile(1), "srs", ("normal",))
    assert len(_normal_tasks(coverage_profile(0), frozenset({"srs"}))) == 54
    assert regression._performance_available(coverage_profile(0), "srs", ("normal",))


def test_level1_compact_pdsch_and_bfw_gentv_plans(tmp_path: Path) -> None:
    from aerial_lls.regression.runregression_gentv import build_runregression_gentv_plan
    from aerial_lls.runtime import ExecutionPolicy

    profile = coverage_profile(1)
    policy = ExecutionPolicy(device="cpu")
    pdsch = build_runregression_gentv_plan(
        profile,
        selected_channels=("pdsch",),
        selected_modes=("gentv",),
        policy=policy,
        workdir=tmp_path,
        dependency_tv_dir=tmp_path,
    )
    bfw = build_runregression_gentv_plan(
        profile,
        selected_channels=("bfw",),
        selected_modes=("gentv",),
        policy=policy,
        workdir=tmp_path,
        dependency_tv_dir=tmp_path,
    )

    assert (
        dict(pdsch.campaign.items[0].resolved.mapping_argument)["selector_context"]
        == "compact"
    )
    assert len(bfw.campaign.items) == 355
    assert {
        f"bfw:{case_id}"
        for case_id in (
            9827,
            9829,
            9831,
            9833,
            9835,
            9837,
            9839,
            9841,
            9843,
            9890,
            9892,
            9894,
            9896,
            9898,
            9900,
            9902,
            9904,
        )
    } <= {item.identity for item in bfw.campaign.items}


def test_perftv_mode_is_not_supported() -> None:
    with pytest.raises(ValueError, match="unsupported mode"):
        regression._selected_modes("perftv")
    with pytest.raises(SystemExit):
        regression_cli._parser().parse_args(["--mode", "perftv"])


@pytest.mark.parametrize("invalid", (True, -1, 4, 2.5, float("nan")))
def test_profile_validation_fails_closed(invalid: object) -> None:
    with pytest.raises(ValueError):
        coverage_profile(invalid)


def test_channel_normalization_matches_lls_contract() -> None:
    selected, selected_all = regression._normalize_channels(["pusch,prach", "CSI-RS"])
    assert selected == ("csirs", "prach", "pusch")
    assert not selected_all
    all_channels, selected_all = regression._normalize_channels("all")
    assert all_channels == regression.CHANNEL_ORDER
    assert selected_all
    with pytest.raises(ValueError, match="cannot be combined"):
        regression._normalize_channels(["all", "pusch"])


def test_performance_group_normalization_accepts_repeated_and_comma_values() -> None:
    assert regression._normalize_performance_groups(["mmimo,normal", "bler"]) == (
        "normal",
        "bler",
        "mmimo",
    )
    assert regression._normalize_performance_groups("ordinary") == ("normal",)
    with pytest.raises(ValueError, match="cannot be combined"):
        regression._normalize_performance_groups(["all", "bler"])


def test_normal_performance_group_excludes_bler_and_mmimo(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ordinary_stage = regression.StageResult(
        channel="pusch",
        mode="performance",
        status="PASS",
        elapsed_seconds=1.0,
        details="ordinary",
    )
    ordinary_calls: list[frozenset[str]] = []

    @contextmanager
    def group_scope(args: argparse.Namespace, _group: str):
        yield args

    def run_ordinary(_profile, _args, channels):
        ordinary_calls.append(channels)
        return (ordinary_stage,)

    def unexpected_supplemental(*_args, **_kwargs):
        pytest.fail("normal performance dispatched a supplemental group")

    monkeypatch.setattr(
        regression, "persistent_case_pool", lambda *_args, **_kwargs: nullcontext()
    )
    monkeypatch.setattr(regression, "_performance_group_scope", group_scope)
    monkeypatch.setattr(regression, "_run_ordinary_performance", run_ordinary)
    monkeypatch.setattr(regression, "_run_pusch_performance", unexpected_supplemental)
    monkeypatch.setattr(regression, "_run_pdsch_performance", unexpected_supplemental)
    args = argparse.Namespace(
        workers=1,
        native_threads=1,
        torch_threads=1,
        device="cuda:0",
        fidelity="fast",
        precision="fp64",
        noise_backend="threefry",
        workdir=tmp_path,
    )

    stages = regression._run_performance_profile(
        coverage_profile(1), args, ("pusch",), ("normal",)
    )

    assert stages == (ordinary_stage,)
    assert ordinary_calls == [frozenset({"pusch"})]


def test_artifact_output_root_matches_lls_layout(tmp_path: Path) -> None:
    assert regression._artifact_output_root(tmp_path) == (tmp_path / "GPU_test_input")


@pytest.mark.parametrize(
    ("level", "mode", "should_delete"),
    [
        (0, "gentv", True),
        (1, "gentv", True),
        (2, "gentv", False),
        (3, "gentv", False),
        (1, "compliance", False),
        (1, "performance", False),
    ],
)
def test_disabled_tv_cleanup_only_applies_to_level_0_1_gentv(
    tmp_path: Path,
    level: int,
    mode: str,
    should_delete: bool,
) -> None:
    tv_root = tmp_path / "GPU_test_input"
    tv_root.mkdir()
    disabled = tv_root / "disabled_TVnr_1234_gNB_FAPI_s0.h5"
    disabled.write_text("generated", encoding="utf-8")
    dft_configs = [tv_root / f"Cfg_{case_id}.yaml" for case_id in (7377, 7378)]
    for config in dft_configs:
        config.write_text("generated", encoding="utf-8")
    legacy_disabled_config = tv_root / "Cfg_7374.yaml"
    legacy_disabled_config.write_text("keep", encoding="utf-8")
    ordinary = tv_root / "TVnr_1234_gNB_FAPI_s0.h5"
    ordinary.write_text("generated", encoding="utf-8")
    unrelated = tmp_path / "disabled_outside_tv_dir.h5"
    unrelated.write_text("keep", encoding="utf-8")
    (tv_root / "disabled_directory").mkdir()

    deleted = regression._cleanup_disabled_gentv_files(tmp_path, level, mode)

    assert deleted == 3 * int(should_delete)
    assert disabled.exists() is not should_delete
    assert all(config.exists() is not should_delete for config in dft_configs)
    assert legacy_disabled_config.is_file()
    assert ordinary.is_file()
    assert unrelated.is_file()
    assert (tv_root / "disabled_directory").is_dir()


@pytest.mark.parametrize("level", [1, 2, 3])
def test_runsim_cleanup_removes_only_selected_transient_outputs(
    tmp_path: Path,
    level: int,
) -> None:
    tv_root = tmp_path / "GPU_test_input"
    tv_root.mkdir()
    names = (
        "template_DL_gNB_FAPI_s0.h5",
        "template_UL_gNB_FAPI_s0.h5",
        "template_UL_PUCCH_F0_gNB_CUPHY_s0p1.h5",
        "cfg_list_gNB_FAPI_s0.h5",
        "cfg_list_UL_PUSCH_gNB_CUPHY_s5p0.h5",
        "pusch_pcap_example_gNB_FAPI_s0.h5",
        "pdsch_pcap_example_gNB_FAPI_s0.h5",
        "pdcch_pcap_example_gNB_FAPI_s0.h5",
        "TVnr_7201_gNB_FAPI_s0.h5",
    )
    for name in names:
        (tv_root / name).write_text("generated", encoding="utf-8")
    for name in ("cfg_template.yaml", "cfg_template_DL.yaml", "cfg_template_UL.yaml"):
        (tmp_path / name).write_text("generated", encoding="utf-8")
    (tv_root / "template_DL_directory").mkdir()
    (tv_root / "template_DL_reference.h5").write_text("keep", encoding="utf-8")
    (tv_root / "pusch_pcap_example_notes.txt").write_text("keep", encoding="utf-8")
    for name in (
        "prach_pcap_example_gNB_FAPI_s15.yaml",
        "ssb_pcap_example_gNB_FAPI_s0.yaml",
    ):
        (tv_root / name).write_text("generated", encoding="utf-8")
    (tv_root / "ssb_pcap_example_notes.yaml").write_text("keep", encoding="utf-8")

    _cleanup_generated_runsim_files(tmp_path, runsim_profile(level))

    assert (tmp_path / "cfg_template.yaml").is_file()
    assert not (tmp_path / "cfg_template_DL.yaml").exists()
    assert not (tmp_path / "cfg_template_UL.yaml").exists()
    assert (tv_root / "template_DL_directory").is_dir()
    assert (tv_root / "template_DL_reference.h5").is_file()
    assert (tv_root / "pusch_pcap_example_notes.txt").is_file()
    assert (tv_root / "ssb_pcap_example_notes.yaml").is_file()
    for name in (
        "prach_pcap_example_gNB_FAPI_s15.yaml",
        "ssb_pcap_example_gNB_FAPI_s0.yaml",
    ):
        assert (tv_root / name).exists() is (level == 3)
    assert (tv_root / "TVnr_7201_gNB_FAPI_s0.h5").is_file()
    for name in names[:3] + names[5:7]:
        assert not (tv_root / name).exists()
    assert (tv_root / names[3]).exists() is (level == 3)
    assert (tv_root / names[4]).exists() is (level == 3)
    assert (tv_root / names[7]).exists() is (level == 3)


def test_unified_runsim_campaign_cleans_transient_outputs_after_writing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from aerial_lls.regression import campaign as campaign_module
    from aerial_lls.regression import runregression_gentv as gentv_module

    tv_root = tmp_path / "GPU_test_input"
    transient = (
        "template_DL_gNB_FAPI_s0.h5",
        "template_UL_gNB_FAPI_s0.h5",
        "cfg_list_gNB_FAPI_s0.h5",
        "pusch_pcap_example_gNB_FAPI_s0.h5",
        "pdcch_pcap_example_gNB_FAPI_s0.h5",
    )
    permanent = "TVnr_7201_gNB_FAPI_s0.h5"

    def build_plan(_profile: object, **_kwargs: object) -> object:
        return argparse.Namespace(campaign=object())

    def project(_plan: object, _outcome: object) -> tuple[object, ...]:
        assert all((tv_root / name).is_file() for name in transient)
        return (
            gentv_module.GentvStageSummary("runsim", "gentv", "PASS", 0.0, "campaign"),
        )

    class Scheduler:
        def __init__(self, workers: int, *, native_threads: int) -> None:
            del workers, native_threads

        def __enter__(self):
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def run(self, _plan: object) -> object:
            tv_root.mkdir()
            for name in (*transient, permanent):
                (tv_root / name).write_text("generated", encoding="utf-8")
            for name in ("cfg_template_DL.yaml", "cfg_template_UL.yaml"):
                (tmp_path / name).write_text("generated", encoding="utf-8")
            return argparse.Namespace(work=(), elapsed_seconds=0.0)

    monkeypatch.setattr(gentv_module, "build_runregression_gentv_plan", build_plan)
    monkeypatch.setattr(gentv_module, "project_runregression_gentv", project)
    monkeypatch.setattr(campaign_module, "CampaignScheduler", Scheduler)

    result = regression.runRegression(
        1,
        channels="runsim",
        mode="gentv",
        workers=1,
        workdir=tmp_path,
    )

    assert result.passed
    assert all(not (tv_root / name).exists() for name in transient)
    assert all(
        not (tmp_path / name).exists()
        for name in ("cfg_template_DL.yaml", "cfg_template_UL.yaml")
    )
    assert (tv_root / permanent).is_file()


def test_frozen_lls_level3_fast_inventory_is_complete() -> None:
    lines = (
        (
            PROJECT_ROOT
            / "tests"
            / "fixtures"
            / "governance"
            / "lls_level3_fast_artifact_manifest.txt"
        )
        .read_text(encoding="utf-8")
        .splitlines()[4:]
    )
    assert len(lines) == 159
    assert len(set(lines)) == 159
    assert sum(line.startswith("GPU_test_input/") for line in lines) == 156
    assert set(lines[-3:]) == {
        "cfg_template.yaml",
        "cfg_template_DL.yaml",
        "cfg_template_UL.yaml",
    }
    assert "GPU_test_input/TVnr_9474_gNB_FAPI_s0.h5" in lines
    assert "GPU_test_input/TVnr_ULMIX_21843_gNB_FAPI_s13.h5" in lines
    assert "GPU_test_input/Cfg_0101.yaml" not in lines


def test_dlmix_detection_diagnostics_do_not_fail_gentv(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = []

    def run_dlmix(*_args, **kwargs):
        calls.append(kwargs)
        return (0, 0, 21, 22, 3)

    monkeypatch.setattr(
        "aerial_lls.regression.applications.gentv.testCompGenTV_dlmix.testCompGenTV_dlmix",
        run_dlmix,
    )
    args = argparse.Namespace(
        workers=4,
        workdir=tmp_path,
        device="cuda:0",
        fidelity="fast",
        precision="fp64",
        noise_backend="threefry",
        torch_threads=1,
        stage_failures=0,
    )

    details = regression._run_dlmix((101, 420), "gentv", args)

    assert args.stage_failures == 0
    assert details == ("cases=2 failures=0 cuPHY=21 FAPI=22 det_errors=3")
    assert calls == [
        {
            "workers": 4,
            "output_root": tmp_path / "GPU_test_input",
            "_device": "cuda:0",
            "_fidelity": "fast",
            "_precision": "fp64",
            "_noise_backend": "threefry",
            "_torch_threads": 1,
            "_perf_pattern": None,
            "_generate_ue_tv": False,
            "_enable_ue_rx": False,
            "_generate_yaml": False,
            "_emit_summary": False,
        }
    ]


def test_dlmix_level1_dispatches_perf_patterns_separately(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = []

    def run_dlmix(*args, **kwargs):
        calls.append((args, kwargs))
        return (0, 0, 2, 3, 0) if kwargs["_perf_pattern"] else (0, 0, 4, 5, 0)

    monkeypatch.setattr(
        "aerial_lls.regression.applications.gentv.testCompGenTV_dlmix.testCompGenTV_dlmix",
        run_dlmix,
    )
    pool_calls = []

    def persistent_pool(workers, *, native_threads):
        pool_calls.append((workers, native_threads))
        return nullcontext()

    monkeypatch.setattr(regression, "persistent_case_pool", persistent_pool)
    args = argparse.Namespace(
        workers=4,
        workdir=tmp_path,
        device="cuda:0",
        fidelity="fast",
        precision="fp64",
        noise_backend="threefry",
        torch_threads=1,
        stage_failures=0,
    )

    details = regression._run_dlmix((101, 7520, 7640), "gentv", args)

    assert details == "cases=3 failures=0 cuPHY=8 FAPI=11 det_errors=0"
    assert [call[0][0] for call in calls] == [(101,), (7520,), (7640,)]
    assert [call[1]["_perf_pattern"] for call in calls] == [None, 103, 107]
    assert pool_calls == [(4, 1)]


def test_dlmix_full_uses_live_full_selector(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from aerial_lls.catalogs.mixed_downlink import full_dlmix_case_ids

    calls = []

    def run_dlmix(*args, **kwargs):
        calls.append((args, kwargs))
        return (0, 0, 0, 0, 0)

    monkeypatch.setattr(
        "aerial_lls.regression.applications.gentv.testCompGenTV_dlmix.testCompGenTV_dlmix",
        run_dlmix,
    )
    monkeypatch.setattr(
        regression, "persistent_case_pool", lambda *args, **kwargs: nullcontext()
    )
    args = argparse.Namespace(
        workers=1,
        workdir=tmp_path,
        device="cpu",
        fidelity="exact",
        precision="fp64",
        noise_backend="threefry",
        torch_threads=1,
        stage_failures=0,
    )

    details = regression._run_dlmix("full", "gentv", args)

    assert details.startswith(f"cases={len(full_dlmix_case_ids())} ")
    assert calls[0][0][0] == "full"
    assert calls[0][1]["selectorContext"] == "full"


def test_ulmix_level1_dispatches_perf_patterns_separately(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    submitted = []

    def run_calls(calls, workers):
        submitted.extend(calls)
        assert workers == 4
        return [
            (
                (0, 0, 2, 3, 0)
                if call[3]["_perf_pattern"] is not None
                else (0, 0, 4, 5, 0),
                "",
            )
            for call in calls
        ]

    monkeypatch.setattr(regression, "run_case_calls", run_calls)
    args = argparse.Namespace(
        workers=4,
        workdir=tmp_path,
        device="cuda:0",
        fidelity="fast",
        precision="fp64",
        noise_backend="threefry",
        torch_threads=1,
        stage_failures=0,
    )

    details = regression._run_ulmix((504, 8712, 8872), "gentv", args)

    assert details == "cases=3 failures=0 cuPHY=8 FAPI=11"
    assert [call[2][0] for call in submitted] == [504, 8712, 8872]
    assert [call[3]["_perf_pattern"] for call in submitted] == [None, 103, 107]
    assert [call[3]["_profile_cases"] for call in submitted] == [True, False, False]


def test_ulmix_full_uses_live_full_selector(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from aerial_lls.catalogs.mixed_uplink import full_ulmix_case_ids

    calls = []

    def run_ulmix(*args, **kwargs):
        calls.append((args, kwargs))
        return (0, 0, 0, 0, 0)

    monkeypatch.setattr(
        "aerial_lls.regression.applications.gentv.testCompGenTV_ulmix.testCompGenTV_ulmix",
        run_ulmix,
    )
    args = argparse.Namespace(
        workers=1,
        workdir=tmp_path,
        device="cpu",
        fidelity="exact",
        precision="fp64",
        noise_backend="threefry",
        torch_threads=1,
        stage_failures=0,
    )

    details = regression._run_ulmix("full", "gentv", args)

    dispatched = tuple(case for positional, _ in calls for case in positional[0])
    assert details.startswith(f"cases={len(full_ulmix_case_ids())} ")
    assert set(dispatched) == set(full_ulmix_case_ids())
    assert len(dispatched) == len(full_ulmix_case_ids())
    assert all(kwargs["_selector_context"] == "full" for _, kwargs in calls)


@pytest.mark.parametrize(
    ("runner", "selection", "expected"),
    (
        (regression._run_dlmix, (101, 7712), "unconfigured DLMIX TVs: 7712"),
        (regression._run_ulmix, (504, 8556), "unconfigured ULMIX TVs: 8556"),
    ),
)
def test_mixed_channel_profiles_reject_unconfigured_cases(
    runner, selection, expected: str
) -> None:
    with pytest.raises(RuntimeError, match=expected):
        runner(selection, "gentv", argparse.Namespace())


@pytest.mark.parametrize(
    ("runner_name", "module_name", "selection", "expected_context"),
    (
        ("_run_ssb", "testCompGenTV_ssb", (1001, 1012), "numeric"),
        ("_run_pdcch", "testCompGenTV_pdcch", 2001, "numeric"),
        ("_run_pdsch", "testCompGenTV_pdsch", "full", "full"),
        ("_run_csirs", "testCompGenTV_csirs", (4001, 4901), "numeric"),
    ),
)
def test_downlink_runners_preserve_selector_context(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    runner_name: str,
    module_name: str,
    selection: object,
    expected_context: str,
) -> None:
    calls = []

    def channel_runner(*_args, **kwargs):
        calls.append(kwargs)
        return (1, 0, 0, 0)

    monkeypatch.setattr(
        f"aerial_lls.regression.applications.gentv.{module_name}.{module_name}",
        channel_runner,
    )
    args = argparse.Namespace(
        workers=1,
        workdir=tmp_path,
        device="cuda:0",
        fidelity="exact",
        precision="fp64",
        noise_backend="threefry",
        torch_threads=1,
        stage_failures=0,
    )

    getattr(regression, runner_name)(selection, "compliance", args)

    assert calls[0]["selectorContext"] == expected_context


def test_bfw_runner_requests_lls_dependency_expansion(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = []

    def run_bfw(*_args, **kwargs):
        calls.append(kwargs)
        return (0, 0, 2, 0)

    monkeypatch.setattr(
        "aerial_lls.regression.applications.gentv.testCompGenTV_bfw.testCompGenTV_bfw",
        run_bfw,
    )
    args = argparse.Namespace(
        workers=1,
        workdir=tmp_path,
        dependency_tv_dir=None,
        device="cuda:0",
        fidelity="fast",
        precision="fp64",
        noise_backend="threefry",
        torch_threads=1,
        stage_failures=0,
    )

    assert regression._run_bfw((9000, 9469), "gentv", args) == ("tvs=2 det_errors=0")
    assert calls[0]["_expand_dependencies"] is True
    assert calls[0]["_dependency_tv_dir"] is None


def test_bfw_runner_reuses_complete_workdir_dependencies(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = []
    dependency_dir = tmp_path / "GPU_test_input"
    dependency_dir.mkdir()
    for case_id in (21833, 21843):
        (dependency_dir / (f"TVnr_ULMIX_{case_id:04d}_gNB_FAPI_s0.h5")).touch()

    monkeypatch.setattr(
        "aerial_lls.regression.applications.gentv.testCompGenTV_bfw.testCompGenTV_bfw",
        lambda *_args, **kwargs: calls.append(kwargs) or (0, 0, 2, 0),
    )
    args = argparse.Namespace(
        workers=1,
        workdir=tmp_path,
        dependency_tv_dir=None,
        device="cuda:0",
        fidelity="fast",
        precision="fp64",
        noise_backend="threefry",
        torch_threads=1,
        stage_failures=0,
    )

    regression._run_bfw((9000, 9469), "gentv", args)

    assert calls[0]["_dependency_tv_dir"] == tmp_path
    assert calls[0]["_expand_dependencies"] is True


def test_orchestrator_returns_typed_pass_stage_with_registered_runner(
    monkeypatch: pytest.MonkeyPatch, tmp_path, capsys: pytest.CaptureFixture[str]
) -> None:
    calls = []

    def runner(selection, mode, args: argparse.Namespace) -> str:
        calls.append((selection, mode, args.workdir))
        return "tvs=5 det_errors=0"

    monkeypatch.setitem(regression.CHANNEL_RUNNERS, "pusch", runner)
    result = regression.runRegression(
        3, channels="pusch", mode="gentv", workers=1, workdir=tmp_path
    )
    assert result.passed
    assert result.stages[0].status == "PASS"
    assert result.stages[0].details == "tvs=5 det_errors=0"
    assert calls == [((7201, 7293, 7324, 7501, 7868), "gentv", tmp_path)]
    assert (
        "Runtime policy (gentv): fidelity=exact precision=fp64 "
        "noise=threefry device=cuda:0"
    ) in capsys.readouterr().out


def test_gentv_reuses_one_pool_across_runsim_and_channels(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    events: list[str] = []
    pool_active = False

    @contextmanager
    def persistent_pool(workers: int, *, native_threads: int):
        nonlocal pool_active
        events.append(f"pool-enter:{workers}:{native_threads}")
        pool_active = True
        try:
            yield
        finally:
            pool_active = False
            events.append("pool-exit")

    def runner(name: str):
        def execute(_selection, _mode, _args: argparse.Namespace) -> str:
            events.append(f"run:{name}:pool={int(pool_active)}")
            return "ok"

        return execute

    monkeypatch.setattr(regression, "persistent_case_pool", persistent_pool)
    for channel in ("runsim", "ssb", "pdcch"):
        monkeypatch.setitem(regression.CHANNEL_RUNNERS, channel, runner(channel))

    result = regression.runRegression(
        3,
        channels="runsim,ssb,pdcch",
        mode="gentv",
        workers=4,
        native_threads=2,
        workdir=tmp_path,
    )

    assert result.passed
    assert events == [
        "pool-enter:4:2",
        "run:runsim:pool=1",
        "run:ssb:pool=1",
        "run:pdcch:pool=1",
        "pool-exit",
    ]


@pytest.mark.parametrize("channel", ("pusch", "srs", "ulmix", "bfw"))
def test_original_gentv_isolates_every_high_memory_family(
    monkeypatch: pytest.MonkeyPatch,
    channel: str,
) -> None:
    args = argparse.Namespace(level=1, workers=16, backend="original")

    assert regression._requires_case_pool_recycle(channel, "gentv", args)


def test_original_gentv_only_reuses_pool_for_lower_memory_families(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    args = argparse.Namespace(level=1, workers=8, backend="original")

    assert regression._requires_case_pool_recycle("srs", "gentv", args)
    assert regression._requires_case_pool_recycle("pusch", "gentv", args)
    assert not regression._requires_case_pool_recycle(
        "prach", "gentv", argparse.Namespace(workers=16, backend="original")
    )
    assert regression._requires_case_pool_recycle(
        "pusch", "gentv", argparse.Namespace(workers=8, backend="graph")
    )
    assert not regression._requires_case_pool_recycle(
        "pusch",
        "gentv",
        argparse.Namespace(level=2, workers=4, backend="original"),
    )
    assert not regression._requires_case_pool_recycle(
        "pusch",
        "compliance",
        argparse.Namespace(level=1, workers=4, backend="original"),
    )
    assert not regression._requires_case_pool_recycle(
        "srs",
        "compliance",
        argparse.Namespace(level=1, workers=4, backend="original"),
    )
    assert regression._requires_case_pool_recycle(
        "ssb",
        "gentv",
        argparse.Namespace(
            level=1,
            workers=8,
            contexts_per_gpu=2,
            backend="original",
        ),
        previous_channel="runsim",
    )
    assert not regression._requires_case_pool_recycle(
        "ssb",
        "gentv",
        argparse.Namespace(
            level=1,
            workers=4,
            contexts_per_gpu=1,
            backend="original",
        ),
        previous_channel="runsim",
    )
    assert regression._requires_case_pool_recycle(
        "dlmix",
        "gentv",
        argparse.Namespace(
            level=1,
            workers=8,
            contexts_per_gpu=2,
            backend="original",
        ),
        previous_channel="csirs",
    )
    assert not regression._requires_case_pool_recycle(
        "dlmix",
        "gentv",
        argparse.Namespace(
            level=1,
            workers=4,
            contexts_per_gpu=1,
            backend="original",
        ),
        previous_channel="csirs",
    )
    assert regression._requires_case_pool_recycle(
        "prach",
        "gentv",
        argparse.Namespace(
            level=1,
            workers=16,
            contexts_per_gpu=4,
            backend="original",
        ),
        previous_channel="dlmix",
    )
    assert not regression._requires_case_pool_recycle(
        "prach",
        "gentv",
        argparse.Namespace(
            level=1,
            workers=8,
            contexts_per_gpu=2,
            backend="original",
        ),
        previous_channel="dlmix",
    )


def test_gentv_releases_parent_cuda_memory_after_each_original_channel(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cleaned: list[str] = []

    def runner(name: str):
        def execute(_selection, _mode, _args: argparse.Namespace) -> str:
            return name

        return execute

    monkeypatch.setattr(
        regression,
        "_release_parent_cuda_memory",
        lambda args: cleaned.append(args.backend),
    )
    for channel in ("pdcch", "csirs"):
        monkeypatch.setitem(regression.CHANNEL_RUNNERS, channel, runner(channel))

    result = regression.runRegression(
        3,
        channels="pdcch,csirs",
        mode="gentv",
        workers=1,
        workdir=tmp_path,
        backend="original",
    )

    assert result.passed
    assert cleaned == ["original", "original"]


def test_compliance_reuses_one_pool_across_channels(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    events: list[str] = []
    pool_active = False

    @contextmanager
    def persistent_pool(workers: int, *, native_threads: int):
        nonlocal pool_active
        events.append(f"pool-enter:{workers}:{native_threads}")
        pool_active = True
        try:
            yield
        finally:
            pool_active = False
            events.append("pool-exit")

    def runner(name: str):
        def execute(_selection, _mode, _args: argparse.Namespace) -> str:
            events.append(f"run:{name}:pool={int(pool_active)}")
            return "checks=1 failures=0 det_errors=0"

        return execute

    monkeypatch.setattr(regression, "persistent_case_pool", persistent_pool)
    for channel in ("ssb", "pdcch"):
        monkeypatch.setitem(regression.CHANNEL_RUNNERS, channel, runner(channel))

    result = regression.runRegression(
        3,
        channels="ssb,pdcch",
        mode="compliance",
        workers=4,
        native_threads=2,
        workdir=tmp_path,
    )

    assert result.passed
    assert events == [
        "pool-enter:4:2",
        "run:ssb:pool=1",
        "run:pdcch:pool=1",
        "pool-exit",
    ]


@pytest.mark.parametrize("channel", ("ulmix", "bfw"))
def test_explicit_noncompliance_channel_fails_like_lls(tmp_path, channel: str) -> None:
    result = regression.runRegression(
        3, channels=channel, mode="compliance", workers=1, workdir=tmp_path
    )
    assert not result.passed
    assert result.stages == (
        regression.StageResult(
            channel=channel,
            mode="compliance",
            status="FAIL",
            elapsed_seconds=0.0,
            details="no compliance backend",
        ),
    )


def test_cli_help_exposes_lls_options(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        regression_cli.main(["--help"])
    assert exit_info.value.code == 0
    output = capsys.readouterr().out
    for option in (
        "--level",
        "--channel",
        "--mode",
        "--performance-group",
        "--workers",
        "--native-threads",
        "--gpu-ids",
        "--workdir",
        "--dependency-tv-dir",
        "--device",
        "--execution",
        "--precision",
        "--noise-backend",
        "--legacy-slot-channel",
        "--continuous-slot-channel",
        "--torch-threads",
        "--output",
    ):
        assert option in output
    assert "--fidelity" not in output
    assert "--execution-lane" not in output


def test_legacy_slot_channel_is_default_for_unified_regression() -> None:
    parser = regression_cli._parser()
    assert parser.parse_args([]).legacy_slot_channel
    assert parser.parse_args(["--legacy-slot-channel"]).legacy_slot_channel
    assert not parser.parse_args(["--continuous-slot-channel"]).legacy_slot_channel


def test_original_backend_is_default_for_unified_regression() -> None:
    assert regression_cli._parser().parse_args([]).backend == "original"
    defaults = regression.runRegression.__kwdefaults__
    assert defaults is not None
    assert defaults["backend"] == "original"


def test_unified_regression_defaults_to_eight_workers_on_four_gpus() -> None:
    args = regression_cli._parser().parse_args([])
    defaults = regression.runRegression.__kwdefaults__

    assert args.workers == 8
    assert args.gpu_ids == "least-loaded"
    assert args.contexts_per_gpu == 2
    assert defaults is not None
    assert defaults["workers"] == 8


def test_cli_forwards_legacy_slot_channel_to_unified_regression(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def run(level: int, **options: object) -> regression.RegressionResult:
        captured.update(options)
        return regression.RegressionResult(
            level=level,
            requested_channels=("pusch",),
            requested_mode="performance",
            stages=(),
            elapsed_seconds=0.0,
        )

    monkeypatch.setattr(regression, "configure_gpu_ids", lambda *_args, **_kwargs: ())
    monkeypatch.setattr(regression, "runRegression", run)

    assert (
        regression_cli.main(
            [
                "--level",
                "2",
                "--channel",
                "pusch",
                "--mode",
                "performance",
                "--legacy-slot-channel",
            ]
        )
        == 0
    )
    assert captured["legacy_slot_channel"] is True


def test_programmatic_unified_regression_propagates_legacy_slot_channel(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    captured: list[bool] = []

    def run_profile(_profile, args, _channels, _groups, **_kwargs):
        captured.append(args.legacy_slot_channel)
        return ()

    monkeypatch.setattr(regression, "_run_performance_profile", run_profile)

    result = regression.runRegression(
        2,
        channels="pusch",
        mode="performance",
        workers=1,
        workdir=tmp_path,
        legacy_slot_channel=True,
    )

    assert result.passed
    assert captured == [True]


def test_performance_profile_runs_one_campaign_per_channel(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from aerial_lls.regression import runregression_performance as performance_module

    built: list[tuple[str, ...]] = []
    executed: list[str] = []

    def build_plan(
        _profile: object,
        *,
        selected_channels: tuple[str, ...],
        report_root: Path,
        **_kwargs: object,
    ) -> object:
        built.append(selected_channels)
        return argparse.Namespace(
            campaign=argparse.Namespace(
                identity=selected_channels[0],
                items=(argparse.Namespace(stage="normal:test"),),
            ),
            report_root=report_root,
        )

    def project(plan: object, outcome: object, *, append_reports: bool):
        assert append_reports
        return (
            (
                str(plan.campaign.identity),
                "PASS",
                0.0,
                f"items={len(outcome.work)}",
            ),
        )

    class Scheduler:
        def run(self, campaign: object) -> object:
            executed.append(str(campaign.identity))
            return argparse.Namespace(work=(), elapsed_seconds=0.0)

    monkeypatch.setattr(
        performance_module, "build_runregression_performance_plan", build_plan
    )
    monkeypatch.setattr(
        performance_module, "project_runregression_performance", project
    )
    args = argparse.Namespace(
        device="cpu",
        fidelity="fast",
        precision="fp32",
        noise_backend="torch",
        torch_threads=1,
        backend="original",
        graph_scope="stage",
        graph_warmup=1,
        plan_cache_mib=1024,
        require_graph=False,
        report_backend_decisions=False,
        performance_runtime_configs=None,
        workdir=tmp_path,
        legacy_slot_channel=True,
        workers=2,
        native_threads=1,
    )

    stages = regression._run_performance_profile(
        coverage_profile(2),
        args,
        ("prach", "pusch"),
        ("normal", "bler", "mmimo"),
        scheduler=Scheduler(),
    )

    assert built == [("pusch",), ("prach",)]
    assert executed == ["pusch", "prach"]
    assert [stage.channel for stage in stages] == ["pusch", "prach"]
    assert (tmp_path / "GPU_test_input" / "refPerf.txt").exists()
    assert not (tmp_path / "GPU_test_input" / "refPuschBler.txt").exists()
    assert not (tmp_path / "GPU_test_input" / "refMmimoPerf.txt").exists()


def test_performance_profile_continues_after_channel_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from aerial_lls.regression import runregression_performance as performance_module

    executed: list[str] = []

    def build_plan(
        _profile: object,
        *,
        selected_channels: tuple[str, ...],
        report_root: Path,
        **_kwargs: object,
    ) -> object:
        channel = selected_channels[0]
        return argparse.Namespace(
            campaign=argparse.Namespace(
                identity=channel,
                items=(argparse.Namespace(stage="normal:test"),),
            ),
            report_root=report_root,
        )

    def project(plan: object, outcome: object, *, append_reports: bool):
        assert append_reports
        status = "FAIL" if plan.campaign.identity == "pusch" else "PASS"
        return (
            (
                str(plan.campaign.identity),
                status,
                0.0,
                f"items={len(outcome.work)}",
            ),
        )

    class Scheduler:
        def run(self, campaign: object) -> object:
            executed.append(str(campaign.identity))
            return argparse.Namespace(work=(), elapsed_seconds=0.0)

    monkeypatch.setattr(
        performance_module, "build_runregression_performance_plan", build_plan
    )
    monkeypatch.setattr(
        performance_module, "project_runregression_performance", project
    )
    args = argparse.Namespace(
        device="cpu",
        fidelity="fast",
        precision="fp32",
        noise_backend="torch",
        torch_threads=1,
        backend="original",
        graph_scope="stage",
        graph_warmup=1,
        plan_cache_mib=1024,
        require_graph=False,
        report_backend_decisions=False,
        performance_runtime_configs=None,
        workdir=tmp_path,
        legacy_slot_channel=True,
        workers=2,
        native_threads=1,
    )

    stages = regression._run_performance_profile(
        coverage_profile(2),
        args,
        ("prach", "pusch"),
        ("normal",),
        scheduler=Scheduler(),
    )

    assert executed == ["pusch", "prach"]
    assert [(stage.channel, stage.status) for stage in stages] == [
        ("pusch", "FAIL"),
        ("prach", "PASS"),
    ]


def test_cli_gpu_affinity_uses_lls_round_robin_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parser = regression_cli._parser()
    args = parser.parse_args(
        ["--channel", "pusch", "--workers", "4", "--gpu-ids", "2,3"]
    )
    calls = []

    def resolve(device, value, *, workers, contexts_per_gpu):
        calls.append((device, value, workers, contexts_per_gpu))
        return "cuda:2", (2, 3)

    monkeypatch.setattr(regression, "resolve_cli_device", resolve)
    regression_cli._resolve_cli(parser, args)

    assert calls == [(None, "2,3", 4, 2)]
    assert args.device == "cuda:2"


def test_runregression_defaults_normal_performance_to_fast_fp64_threefry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parser = regression_cli._parser()
    args = parser.parse_args(
        [
            "--channel",
            "pusch",
            "--mode",
            "performance",
        ]
    )
    monkeypatch.setattr(
        regression, "configure_gpu_ids", lambda _value, *, workers, contexts_per_gpu: ()
    )

    regression_cli._resolve_cli(parser, args)

    assert args.fidelity == "fast"
    assert args.precision == "fp64"
    assert args.noise_backend == "threefry"
    assert args.performance_runtime_configs["normal"].precision == "fp64"
    assert args.performance_runtime_configs["normal"].noise_backend == "threefry"
    assert args.performance_runtime_configs["bler"].precision == "fp64"
    assert args.performance_runtime_configs["bler"].noise_backend == "threefry"
    assert args.performance_runtime_configs["mmimo"].precision == "fp64"
    assert args.performance_runtime_configs["mmimo"].noise_backend == "threefry"


def test_performance_lane_accepts_fast_fp32_threefry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parser = regression_cli._parser()
    args = parser.parse_args(
        [
            "--channel",
            "pusch",
            "--mode",
            "performance",
            "--execution",
            "fast",
            "--precision",
            "fp32",
            "--noise-backend",
            "threefry",
        ]
    )
    monkeypatch.setattr(
        regression, "configure_gpu_ids", lambda _value, *, workers, contexts_per_gpu: ()
    )

    regression_cli._resolve_cli(parser, args)

    assert args.fidelity == "fast"
    assert args.precision == "fp32"
    assert args.noise_backend == "threefry"


def test_performance_lane_accepts_fast_fp64_threefry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parser = regression_cli._parser()
    args = parser.parse_args(
        [
            "--channel",
            "pusch",
            "--mode",
            "performance",
            "--execution",
            "fast",
            "--precision",
            "fp64",
            "--noise-backend",
            "threefry",
        ]
    )
    monkeypatch.setattr(
        regression, "configure_gpu_ids", lambda _value, *, workers, contexts_per_gpu: ()
    )

    regression_cli._resolve_cli(parser, args)

    assert args.fidelity == "fast"
    assert args.precision == "fp64"
    assert args.noise_backend == "threefry"


def test_fast_gentv_resolves_lls_fp64_threefry_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parser = regression_cli._parser()
    args = parser.parse_args(
        ["--channel", "pusch", "--mode", "gentv", "--execution", "fast"]
    )
    monkeypatch.setattr(
        regression, "configure_gpu_ids", lambda _value, *, workers, contexts_per_gpu: ()
    )

    regression_cli._resolve_cli(parser, args)

    assert args.fidelity == "fast"
    assert args.precision == "fp64"
    assert args.noise_backend == "threefry"
    assert args.runtime_configs["gentv"].fidelity == "fast"


def test_fast_compliance_resolves_lls_fp64_threefry_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parser = regression_cli._parser()
    args = parser.parse_args(
        ["--channel", "pusch", "--mode", "compliance", "--execution", "fast"]
    )
    monkeypatch.setattr(
        regression, "configure_gpu_ids", lambda _value, *, workers, contexts_per_gpu: ()
    )

    regression_cli._resolve_cli(parser, args)

    assert args.fidelity == "fast"
    assert args.precision == "fp64"
    assert args.noise_backend == "threefry"
    assert args.runtime_configs["compliance"].fidelity == "fast"


def test_level3_ordinary_groups_distribute_cases_through_persistent_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    def run_calls(payloads, workers, *, native_threads):
        calls.extend(payloads)
        assert workers == 4
        assert native_threads == 1
        results = []
        for payload in payloads:
            case_id = payload[2][0]
            point = argparse.Namespace(
                case_id=case_id,
                csi1_ber=0.0,
                csi2_ber=0.0,
                tber=0.0,
                cfo_error_hz=0.0,
                timing_error_microseconds=0.0,
                sinr_error_db=0.0,
                post_eq_sinr_error_db=0.0,
            )
            results.append((((point,), 1.0, 2.0), ""))
        return results

    monkeypatch.setattr(regression, "run_case_calls", run_calls)
    args = argparse.Namespace(
        workers=4,
        device="cuda:4",
        fidelity="fast",
        precision="fp32",
        noise_backend="torch",
        torch_threads=1,
    )

    stages = regression._run_pusch_performance_in_pool(coverage_profile(3), args)

    assert [call[2][0] for call in calls] == [7001, 7912, 7992]
    assert all(stage.status == "PASS" for stage in stages)


def test_level3_prach_performance_runs_false_then_miss_groups(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    def run_calls(payloads, workers, *, native_threads):
        del workers, native_threads
        calls.extend(payloads)
        point = argparse.Namespace(pfd=0.0, pmd=0.0)
        return [(((point,), 1.0, 2.0), "") for _payload in payloads]

    monkeypatch.setattr(regression, "run_case_calls", run_calls)
    monkeypatch.setattr(
        regression,
        "persistent_case_pool",
        lambda _workers, *, native_threads: nullcontext(),
    )
    args = argparse.Namespace(
        workers=4,
        native_threads=1,
        device="cuda:4",
        fidelity="fast",
        precision="fp32",
        noise_backend="torch",
        torch_threads=1,
    )

    stages = regression._run_prach_performance(coverage_profile(3), args)

    assert [call[2][0] for call in calls] == [5001, 5001]
    assert [call[2][1]["false_detection"] for call in calls] == [True, False]
    assert len(stages) == 2
    assert all(stage.status == "PASS" for stage in stages)


def test_pusch_stage_consumes_lls_programmatic_tuple(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls = []

    def pusch(*args, **kwargs):
        calls.append((args, kwargs))
        return 2, 0, 0, 0

    monkeypatch.setattr(
        "aerial_lls.regression.applications.gentv.testCompGenTV_pusch.testCompGenTV_pusch",
        pusch,
    )
    runtime = argparse.Namespace(
        workers=4,
        native_threads=1,
        workdir=tmp_path,
        device="cuda:0",
        fidelity="exact",
        precision="fp64",
        noise_backend="threefry",
        torch_threads=1,
    )

    details = regression._run_pusch((7201, 7202), "compliance", runtime)

    assert details == "checks=2 failures=0 det_errors=0"
    assert calls[0][0][:2] == ((7201, 7202), "testCompliance")
    assert calls[0][1]["workers"] == 4
    assert calls[0][1]["complianceBackend"] == "matlab"
    assert calls[0][1]["_fidelity"] == "exact"
    assert calls[0][1]["_precision"] == "fp64"
    assert calls[0][1]["_noise_backend"] == "threefry"
    assert runtime.stage_failures == 0


def test_pusch_gentv_forwards_fast_workload_policy(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls = []

    def pusch(*args, **kwargs):
        calls.append((args, kwargs))
        return 0, 0, 2, 0

    monkeypatch.setattr(
        "aerial_lls.regression.applications.gentv.testCompGenTV_pusch.testCompGenTV_pusch",
        pusch,
    )
    runtime = argparse.Namespace(
        workers=4,
        native_threads=1,
        workdir=tmp_path,
        device="cuda:0",
        fidelity="fast",
        precision="fp64",
        noise_backend="threefry",
        torch_threads=1,
    )

    details = regression._run_pusch((7201, 7202), "gentv", runtime)

    assert details == "tvs=2 det_errors=0"
    assert calls[0][0][:2] == ((7201, 7202), "genTV")
    assert calls[0][1]["_fidelity"] == "fast"
    assert calls[0][1]["_precision"] == "fp64"
    assert calls[0][1]["_noise_backend"] == "threefry"


def test_runtime_mapping_activates_the_selected_stage(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    activated = []

    class Runtime:
        device = "cuda:7"
        fidelity = "exact"
        precision = "fp64"
        noise_backend = "threefry"
        torch_threads = 3

        def activate(self) -> None:
            activated.append(True)

    def runner(selection, mode, args: argparse.Namespace) -> str:
        assert args.device == "cuda:7"
        assert args.torch_threads == 3
        return "ok"

    monkeypatch.setitem(regression.CHANNEL_RUNNERS, "pusch", runner)
    result = regression.runRegression(
        3,
        channels="pusch",
        mode="gentv",
        workers=1,
        workdir=tmp_path,
        runtime_configs={"gentv": Runtime()},
    )
    assert result.passed
    assert activated == [True]


def test_gentv_and_compliance_run_as_separate_mode_channel_campaigns(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from aerial_lls.regression import campaign as campaign_module
    from aerial_lls.regression import runregression_gentv as gentv_module

    resolved: list[tuple[str, str, str]] = []
    recycled_modes: list[str] = []

    class Runtime:
        device = "cpu"
        precision = "fp64"
        noise_backend = "threefry"
        torch_threads = 1
        backend = "original"
        graph_scope = "stage"
        graph_warmup = 3
        plan_cache_mib = 1024
        require_graph = False
        report_backend_decisions = False

        def __init__(self, fidelity: str) -> None:
            self.fidelity = fidelity

        def activated(self):
            return nullcontext()

    def build_plan(
        _profile: object,
        *,
        selected_channels: tuple[str, ...],
        selected_modes: tuple[str, ...],
        policy: object,
        workdir: Path,
        dependency_tv_dir: Path | None,
    ) -> object:
        del workdir, dependency_tv_dir
        resolved.append((selected_modes[0], selected_channels[0], str(policy.fidelity)))
        return argparse.Namespace(
            campaign=object(),
            requested_modes=selected_modes,
            requested_channels=selected_channels,
        )

    def project(plan: object, _outcome: object):
        return tuple(
            gentv_module.GentvStageSummary(
                channel=plan.requested_channels[0],
                mode=selected_mode,
                status="PASS",
                elapsed_seconds=0.0,
                details="campaign",
            )
            for selected_mode in plan.requested_modes
        )

    class Scheduler:
        def __init__(self, workers: int, *, native_threads: int) -> None:
            del workers, native_threads

        def __enter__(self):
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def recycle_workers(self) -> None:
            recycled_modes.append("boundary")

        def run(self, plan: object) -> object:
            del plan
            return argparse.Namespace(work=(), elapsed_seconds=0.0)

    monkeypatch.setattr(gentv_module, "build_runregression_gentv_plan", build_plan)
    monkeypatch.setattr(gentv_module, "project_runregression_gentv", project)
    monkeypatch.setattr(campaign_module, "CampaignScheduler", Scheduler)
    monkeypatch.setattr(regression, "_release_parent_cuda_memory", lambda _args: None)
    monkeypatch.setattr(
        regression,
        "_run_performance_profile",
        lambda *_args, **_kwargs: (
            regression.StageResult(
                channel="pusch",
                mode="performance",
                status="PASS",
                elapsed_seconds=0.0,
                details="campaign",
            ),
        ),
    )

    result = regression.runRegression(
        3,
        channels=("prach", "pusch"),
        mode="all",
        workers=1,
        workdir=tmp_path,
        runtime_configs={
            "gentv": Runtime("exact"),
            "compliance": Runtime("fast"),
        },
    )

    assert result.passed
    assert resolved == [
        ("gentv", "prach", "exact"),
        ("gentv", "pusch", "exact"),
        ("compliance", "prach", "fast"),
        ("compliance", "pusch", "fast"),
    ]
    assert recycled_modes == ["boundary"] * 2


def test_mode_all_skips_empty_performance_campaign(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from aerial_lls.regression import campaign as campaign_module
    from aerial_lls.regression import runregression_gentv as gentv_module

    def build_plan(
        _profile: object, *, selected_modes: tuple[str, ...], **_kwargs: object
    ) -> object:
        return argparse.Namespace(campaign=object(), requested_modes=selected_modes)

    def project(plan: object, _outcome: object):
        return tuple(
            gentv_module.GentvStageSummary(
                channel="csirs",
                mode=selected_mode,
                status="PASS",
                elapsed_seconds=0.0,
                details="campaign",
            )
            for selected_mode in plan.requested_modes
        )

    class Scheduler:
        def __init__(self, workers: int, *, native_threads: int) -> None:
            del workers, native_threads

        def __enter__(self):
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def recycle_workers(self) -> None:
            return None

        def run(self, plan: object) -> object:
            del plan
            return argparse.Namespace(work=(), elapsed_seconds=0.0)

    monkeypatch.setattr(gentv_module, "build_runregression_gentv_plan", build_plan)
    monkeypatch.setattr(gentv_module, "project_runregression_gentv", project)
    monkeypatch.setattr(campaign_module, "CampaignScheduler", Scheduler)
    monkeypatch.setattr(regression, "_release_parent_cuda_memory", lambda _args: None)
    monkeypatch.setattr(
        regression,
        "_run_performance_profile",
        lambda *_args, **_kwargs: pytest.fail(
            "empty performance campaign must not be built"
        ),
    )

    result = regression.runRegression(
        2,
        channels="csirs",
        mode="all",
        workers=1,
        workdir=tmp_path,
    )

    assert result.passed
    assert [(stage.mode, stage.status) for stage in result.stages] == [
        ("gentv", "PASS"),
        ("compliance", "PASS"),
        ("performance", "SKIP"),
    ]


def test_observability_policy_difference_keeps_campaigns_separate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from aerial_lls.regression import campaign as campaign_module
    from aerial_lls.regression import runregression_gentv as gentv_module

    resolved: list[tuple[str, ...]] = []

    class Runtime:
        device = "cpu"
        fidelity = "exact"
        precision = "fp64"
        noise_backend = "threefry"
        torch_threads = 1
        backend = "original"
        graph_scope = "stage"
        graph_warmup = 3
        plan_cache_mib = 1024
        require_graph = False

        def __init__(self, report_backend_decisions: bool) -> None:
            self.report_backend_decisions = report_backend_decisions

        def activated(self):
            return nullcontext()

    def build_plan(
        _profile: object, *, selected_modes: tuple[str, ...], **_kwargs: object
    ) -> object:
        resolved.append(selected_modes)
        return argparse.Namespace(campaign=object(), requested_modes=selected_modes)

    def project(plan: object, _outcome: object):
        return tuple(
            gentv_module.GentvStageSummary(
                channel="pusch",
                mode=selected_mode,
                status="PASS",
                elapsed_seconds=0.0,
                details="campaign",
            )
            for selected_mode in plan.requested_modes
        )

    class Scheduler:
        def __init__(self, workers: int, *, native_threads: int) -> None:
            del workers, native_threads

        def __enter__(self):
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def recycle_workers(self) -> None:
            return None

        def run(self, plan: object) -> object:
            del plan
            return argparse.Namespace(work=(), elapsed_seconds=0.0)

    monkeypatch.setattr(gentv_module, "build_runregression_gentv_plan", build_plan)
    monkeypatch.setattr(gentv_module, "project_runregression_gentv", project)
    monkeypatch.setattr(campaign_module, "CampaignScheduler", Scheduler)
    monkeypatch.setattr(regression, "_release_parent_cuda_memory", lambda _args: None)
    monkeypatch.setattr(
        regression,
        "_run_performance_profile",
        lambda *_args, **_kwargs: (
            regression.StageResult(
                channel="pusch",
                mode="performance",
                status="PASS",
                elapsed_seconds=0.0,
                details="campaign",
            ),
        ),
    )

    result = regression.runRegression(
        3,
        channels="pusch",
        mode="all",
        workers=1,
        workdir=tmp_path,
        runtime_configs={
            "gentv": Runtime(False),
            "compliance": Runtime(True),
        },
    )

    assert result.passed
    assert resolved == [("gentv",), ("compliance",)]


def test_daily_pusch_mmimo_stage_runs_selected_four_case_wave(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(regression, "run_case_calls", _passing_ordinary_results)
    monkeypatch.setattr(
        "aerial_lls.test.testPerformance_pusch.main",
        lambda _arguments: pytest.fail(
            "regression must call application APIs, not CLI entrypoints"
        ),
    )
    args = argparse.Namespace(
        workers=1,
        device="cuda:0",
        fidelity="exact",
        precision="fp64",
        noise_backend="threefry",
        torch_threads=1,
        workdir=tmp_path,
    )
    stages = regression._run_pusch_performance(coverage_profile(2), args)
    assert all(stage.status == "PASS" for stage in stages)
    assert stages[-1].details == (
        "mMIMO mode=7 cases=7702,7704,7718,7720 "
        f"report={tmp_path / 'GPU_test_input' / 'refMmimoPerf.txt'}"
    )
    report = tmp_path / "GPU_test_input" / "refMmimoPerf.txt"
    assert report.exists()
    assert "Test mMIMO SRS/BFW/PUSCH performance:" in report.read_text()


def test_pdsch_mmimo_stage_appends_to_shared_report(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import aerial_lls.regression.applications.performance.testPerformance_pdsch as pdsch_performance
    import aerial_lls.runtime.numerical_policy as torch_runtime

    report = tmp_path / "GPU_test_input" / "refMmimoPerf.txt"
    report.parent.mkdir(parents=True)
    report.write_text("PUSCH section\n", encoding="utf-8")

    captured = []

    def run(*_args, **kwargs):
        captured.append(kwargs)
        print("Test mMIMO SRS/BFW/PDSCH performance:")
        print("3702 synthetic passing row")
        return (4, 0, None)

    monkeypatch.setattr(pdsch_performance, "testPerformance_pdsch", run)
    monkeypatch.setattr(
        torch_runtime,
        "RuntimeConfig",
        argparse.Namespace(
            create=lambda **_kwargs: argparse.Namespace(activate=lambda: None)
        ),
    )
    args = argparse.Namespace(
        workers=4,
        device="cuda:0",
        fidelity="exact",
        precision="fp64",
        noise_backend="threefry",
        torch_threads=1,
        workdir=tmp_path,
    )

    stages = regression._run_pdsch_performance(coverage_profile(1), args)

    assert stages[0].status == "PASS"
    content = report.read_text(encoding="utf-8")
    assert content.startswith("PUSCH section\n")
    assert "Test mMIMO SRS/BFW/PDSCH performance:" in content
    assert f"report={report}" in stages[0].details
    assert captured == [
        {
            "workers": 4,
            "_worker_runtime": {
                "device": "cuda:0",
                "fidelity": "exact",
                "precision": "fp64",
                "noise_backend": "threefry",
                "torch_threads": 1,
            },
        }
    ]


def test_full_pusch_bler_profile_dispatches_four_persistent_curves(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[argparse.Namespace] = []

    def performance(arguments: argparse.Namespace) -> int:
        calls.append(arguments)
        return 0

    monkeypatch.setattr(
        "aerial_lls.regression.applications.performance.testPerformance_pusch._run",
        performance,
    )
    original_run_case_calls = regression.run_case_calls

    def run_calls(payloads, workers, *, native_threads):
        payloads = list(payloads)
        if payloads and payloads[0][1] == "_run_pusch_performance_case_timed":
            return _passing_ordinary_results(
                payloads, workers, native_threads=native_threads
            )
        return original_run_case_calls(payloads, workers, native_threads=native_threads)

    monkeypatch.setattr(regression, "run_case_calls", run_calls)
    args = argparse.Namespace(
        workers=1,
        device="cuda:0",
        fidelity="exact",
        precision="fp64",
        noise_backend="threefry",
        torch_threads=1,
        workdir=tmp_path,
    )
    stages = regression._run_pusch_performance(coverage_profile(1), args)
    bler = [stage for stage in stages if "BLER curves=" in stage.details]
    assert len(bler) == 1
    assert bler[0].status == "PASS"
    bler_calls = [call for call in calls if call.frames == 10]
    assert [call.case_set for call in bler_calls] == [[7950], [7977], [7985], [7990]]
    assert [call.snr_offsets for call in bler_calls] == [
        [-0.2, 0.0, 0.2],
        [-0.25, 0.0, 0.25],
        [-2.0, 0.0, 2.0],
        [-1.0, 2.0, 5.0],
    ]
    assert all(call.workers == 1 and call.rel_num == 10000 for call in bler_calls)
    assert all(
        call.fidelity == "exact" and call.precision == "fp64" for call in bler_calls
    )
    assert all(
        call.noise_backend == "threefry" and call.torch_threads == 1
        for call in bler_calls
    )
    assert all(
        call.margin_target is None and not call.legacy_slot_channel
        for call in bler_calls
    )
    assert (tmp_path / "GPU_test_input" / "refPuschBler.txt").exists()


@pytest.mark.parametrize(
    "error", [RuntimeError("synthetic profile failure"), SystemExit(7)]
)
def test_programmatic_performance_failure_publishes_stage_and_phase_timing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    error: BaseException,
) -> None:
    released = []

    def run_profile(*_args, **_kwargs):
        raise error

    monkeypatch.setattr(regression, "_run_performance_profile", run_profile)
    monkeypatch.setattr(
        regression, "_release_parent_cuda_memory", lambda args: released.append(args)
    )
    result = regression.runRegression(
        2,
        channels="pusch",
        mode="performance",
        workers=1,
        workdir=tmp_path,
    )
    assert not result.passed
    assert len(released) == 1
    assert [
        (stage.channel, stage.mode, stage.status, stage.details)
        for stage in result.stages
    ] == [
        ("performance", "performance", "FAIL", f"{type(error).__name__}: {error}"),
    ]
    assert [(timing.name, timing.details) for timing in result.phase_timings] == [
        ("performance", "failed before campaign completion"),
    ]
    assert result.phase_timings[0].elapsed_seconds >= result.stages[0].elapsed_seconds
