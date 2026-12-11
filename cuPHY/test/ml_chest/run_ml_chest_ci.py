#!/usr/bin/env python3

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

"""Configure, build and execute fail-closed ML ChEst host or CC-12 GPU validation.

Run inside the SDK development container. The host lane selects cpu AND mlbased
CTest labels; GPU selects every mlbased registration, plus explicit DGL memcheck.
GPU callers must provide the existing eight-file integration TV directory.
No runner, asset download location or external Jenkins job is assumed here.
"""

import argparse
from collections.abc import Iterable, Mapping, Sequence, Set
import ctypes
import json
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from typing import Literal, TypedDict, Union
import xml.etree.ElementTree as ET


Lane = Literal["host", "gpu"]


class CTestProperty(TypedDict):
    """A CTest JSON property, including non-policy properties."""

    name: str
    value: Union[str, bool, int, float, list[str]]


class CTestRegistrationRequired(TypedDict):
    """Required identity of a CTest registration."""

    name: str


class CTestRegistration(CTestRegistrationRequired, total=False):
    """CTest metadata; fresh builds can omit the executable command."""

    command: list[str]
    properties: list[CTestProperty]


class ReportSummaryRequired(TypedDict):
    """Summary fields emitted even when validation fails."""

    lane: Lane
    passed: bool
    report: str


class ReportSummary(ReportSummaryRequired, total=False):
    """Additional summary fields populated as validation progresses."""

    compute_capability: str
    tests: list[str]
    targets: list[str]
    error: str


SOURCE = Path(__file__).resolve().parents[3]
HOST_REQUIRED = {
    "ml_chest_entry_activity_tests",
    "ml_chest_descriptor_expansion_host_tests",
    "ml_chest_interpolation_host_tests",
    "ml_chest_parameter_loader_tests",
    "ml_chest_routing_tests",
    "ml_chest_library_path_tests",
    "ml_chest_padding_tests",
    "ml_chest_runtime_contract_tests",
    "ml_chest_tensor_host_tests",
    "ml_chest_staging_buffer_host_tests",
    "ml_chest_staged_params_tests",
    "ml_chest_ci_runner_tests",
}
GPU_REQUIRED = {
    "ml_chest_validation_tests",
    "ml_chest_validation_concurrent_first_use",
    "ml_chest_nested_graph_tests",
    "ml_chest_tensor_tests",
    "ml_chest_prepared_launch_tests",
    "ml_chest_model_init_tests",
    "ml_chest_model_inactive_tests",
    "test_ml_chest_integration",
    "ml_chest_model_lifecycle_memcheck",
    "ml_chest_model_ring_racecheck",
    "ml_chest_model_ring_synccheck",
}
GPU_CASES = {
    "MatchesPyTorchReferenceUsingMse",
    "ActiveFrequencyPlanSiblingsRunThroughDeviceGraphLaunch",
    "EarlyHarqMlUsesOnlyReadyOccasionThenRewritesFullslot",
    "CapacityOverflowPartitionsMlAndVanillaNumericalOracles",
    "CompactRingSanitizerMatchesStreamDuringGraphReplay",
    "SplitRingReuseMatchesStreamDuringGraphReplay",
    "RepeatedPeerDestructionPreservesEveryPlan",
}
TV_FILES = (
    "TVnr_PUSCH_16prb_1L.h5", "TVnr_PUSCH_64prb_1L.h5",
    "TVnr_PUSCH_136prb_1L.h5", "TVnr_PUSCH_273prb_1L.h5",
    "TVnr_PUSCH_64prb_2L_CDM.h5", "TVnr_PUSCH_273prb_2L_CDM.h5",
    "TVnr_PUSCH_64prb_2L_FDM.h5", "TVnr_PUSCH_273prb_2L_FDM.h5",
)


def require(condition: object, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def configure_command(lane: Lane, build: Path, weights: Path, machine: str) -> list[str]:
    presets = {"x86_64": "minimal-x86", "amd64": "minimal-x86",
               "aarch64": "minimal-arm", "arm64": "minimal-arm"}
    require(machine.lower() in presets, f"unsupported host architecture: {machine}")
    gpu = lane == "gpu"
    command = ["cmake", "--preset", presets[machine.lower()],
               "--toolchain", str(SOURCE / "cuPHY/cmake/toolchains/native"),
               "-B", str(build), "-DENABLE_TESTS=ON", "-DACAR_ENABLE_ML_BFW=OFF",
               f"-DACAR_ENABLE_ML_CHEST={'ON' if gpu else 'OFF'}",
               f"-DCMAKE_CUDA_ARCHITECTURES={'120' if gpu else '80-real'}",
               f"-DML_CHEST_WEIGHTS_DIR={weights}"]
    if gpu:
        command.extend(["-DACAR_ML_CHEST_PLAN_MAX_PRBS=32;64;128;273",
                        "-DML_CHEST_CUDA_ARCHITECTURES=120f-real"])
    else:
        # This target set has no heavy CUDA TUs; its --jobs cap suffices on
        # hosts below the SDK's full-model compile-pool memory requirement.
        command.append("-DACAR_ENABLE_JOB_POOLS=OFF")
    return command


def run(command: Sequence[str], env: Mapping[str, str], log: Path) -> None:
    print("+ " + shlex.join(map(str, command)), flush=True)
    with log.open("w", encoding="utf-8") as output:
        output.write(shlex.join(map(str, command)) + "\n")
        output.flush()
        with subprocess.Popen(command, cwd=SOURCE, env=env, text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as process:
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end="", flush=True)
                output.write(line)
            result = process.wait()
    require(result == 0, f"command exited {result}; see {log}")


def gpu_preflight() -> str:
    # Device zero respects the caller's CUDA_VISIBLE_DEVICES selection, as do the tests.
    driver = ctypes.CDLL("libcuda.so.1")
    require(driver.cuInit(0) == 0, "GPU lane requires a usable CUDA driver/device")
    device = ctypes.c_int()
    require(driver.cuDeviceGet(ctypes.byref(device), 0) == 0, "no visible CUDA device zero")
    major, minor = ctypes.c_int(), ctypes.c_int()
    require(driver.cuDeviceComputeCapability(ctypes.byref(major), ctypes.byref(minor), device) == 0,
            "cannot query GPU compute capability")
    require((major.value, minor.value) in {(12, 0), (12, 1)},
            f"delivered model requires CC 12.0/12.1, got {major.value}.{minor.value}")
    require(shutil.which("compute-sanitizer"), "GPU lane requires compute-sanitizer in PATH")
    return f"{major.value}.{minor.value}"


def discover(build: Path, lane: Lane, env: Mapping[str, str]) -> list[CTestRegistration]:
    command = ["ctest", "--test-dir", str(build), "--show-only=json-v1"]
    result = subprocess.run(command, cwd=SOURCE, env=env, text=True, capture_output=True, check=True)
    selected: list[CTestRegistration] = []
    for test in json.loads(result.stdout)["tests"]:
        properties = {item["name"]: item["value"] for item in test.get("properties", [])}
        labels = set(properties.get("LABELS", []))
        if "mlbased" not in labels or (lane == "host" and "cpu" not in labels):
            continue
        require(not properties.get("DISABLED", False), f"required ML test is disabled: {test['name']}")
        # Test properties must not override the runner's filter/output policy.
        for property_name in ("ENVIRONMENT", "ENVIRONMENT_MODIFICATION"):
            for assignment in properties.get(property_name, []):
                require(not assignment.startswith("GTEST_"), f"test overrides GTest policy: {test['name']}")
        selected.append(test)
    names = {test["name"] for test in selected}
    required = HOST_REQUIRED | (GPU_REQUIRED if lane == "gpu" else set())
    require(required <= names, f"missing ML CTest registrations/labels: {sorted(required - names)}")
    return selected


def build_targets(tests: Iterable[CTestRegistration]) -> list[str]:
    # CTest omits `command` when an executable has not been built yet. Keep
    # registration-to-target aliases explicit so a fresh CI checkout works too.
    aliases = {
        "ml_chest_validation_concurrent_first_use": "ml_chest_validation_tests",
        "ml_chest_model_lifecycle_memcheck": "ml_chest_model_inactive_tests",
        "ml_chest_model_ring_racecheck": "ml_chest_model_inactive_tests",
        "ml_chest_model_ring_synccheck": "ml_chest_model_inactive_tests",
    }
    script_tests = {"ml_chest_routing_config", "ml_chest_ci_runner_tests"}
    targets = set()
    for test in tests:
        name = test["name"]
        if name not in script_tests:
            targets.add(aliases.get(name, name))
    require(targets, "no ML executable build targets discovered")
    return sorted(targets)


def host_test_environment(build: Path, report: Path, env: dict[str, str]) -> dict[str, str]:
    try:
        ctypes.CDLL("libcuda.so.1")
        return env
    except OSError:
        pass
    # The official toolkit stub supplies only the loader SONAME. Do not change
    # the caller's environment, use a global /tmp symlink, or apply this to GPU tests.
    cache = (build / "CMakeCache.txt").read_text(encoding="utf-8")
    match = re.search(r"^CUDA_cuda_driver_LIBRARY:FILEPATH=(.+)$", cache, re.MULTILINE)
    require(match is not None, "CUDA driver loader dependency is unavailable")
    assert match is not None
    library = Path(match[1]).resolve()
    require(library.is_file() and "stubs" in library.parts,
            f"host fallback requires the official toolkit driver stub, got {library}")
    stubs = report / "host-driver"
    stubs.mkdir()
    (stubs / "libcuda.so.1").symlink_to(library)
    tests_env = dict(env)
    tests_env["LD_LIBRARY_PATH"] = str(stubs) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    print(f"Host tests only: loader stub {stubs / 'libcuda.so.1'} -> {library}")
    return tests_env


def check_reports(report: Path, expected: Set[str]) -> set[str]:
    cases = ET.parse(report / "ctest.xml").getroot().findall(".//testcase")
    require({case.attrib["name"] for case in cases} == expected,
            "CTest report does not contain exactly the selected ML registrations")
    for case in cases:
        require(case.find("skipped") is None and case.find("failure") is None
                and case.find("error") is None and case.attrib.get("status") not in {"notrun", "disabled"},
                f"CTest did not pass: {case.attrib['name']}")
    results = list((report / "gtest").glob("*.xml"))
    require(results, "no GoogleTest XML results produced")
    executed = set()
    for result in results:
        tests = ET.parse(result).getroot().findall(".//testcase")
        require(tests, f"zero GoogleTest cases executed: {result}")
        for test in tests:
            require(test.find("skipped") is None and test.find("failure") is None
                    and test.find("error") is None
                    and test.attrib.get("status") != "notrun"
                    and test.attrib.get("result") not in {"skipped", "suppressed"},
                    f"skipped/failed GoogleTest case: {test.attrib.get('classname')}.{test.attrib.get('name')}")
            executed.add(test.attrib["name"].split("/")[0])
    log = (report / "ctest.log").read_text(encoding="utf-8")
    require(not re.search(r"\[\s*SKIPPED\s*\]|\b0 tests from 0 test suites", log),
            "ML validation must not pass with skipped or zero-case GoogleTest suites")
    return executed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lane", choices=("host", "gpu"), required=True)
    parser.add_argument("--build-dir", type=Path)
    parser.add_argument("--report-dir", type=Path)
    parser.add_argument("--tv-dir", type=Path, default=os.environ.get("ML_CHEST_VALIDATION_TV_DIR"))
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=1200)
    args = parser.parse_args()
    require(args.jobs > 0 and args.timeout > 0, "jobs and timeout must be positive")
    build = (args.build_dir or SOURCE / f"build-ml-chest-{args.lane}").resolve()
    root = (args.report_dir or SOURCE / ".ci-reports" / f"ml-chest-{args.lane}").resolve()
    root.mkdir(parents=True, exist_ok=True)
    report = Path(tempfile.mkdtemp(prefix="run-", dir=root))
    (report / "gtest").mkdir()
    summary: ReportSummary = {"lane": args.lane, "passed": False, "report": str(report)}
    # Prevent inherited GTest filters or runtime overrides from reducing/changing coverage.
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("GTEST_", "MLBASED_"))
           and key not in {"ML_CHEST_PARAMS", "ML_CHEST_SM_LIMIT"}}
    env.update(CCACHE_DISABLE="1", GTEST_OUTPUT=f"xml:{report / 'gtest'}/")
    try:
        weights = SOURCE / "cuPHY/src/cuphy/ml_chest/model/weights/qat_bucket"
        for name in ("params.bin", "params.idx", "hc_numerics.json"):
            path = weights / name
            require(path.is_file() and path.stat().st_size > 0, f"missing model asset: {path}")
            with path.open("rb") as source:
                require(not source.read(128).startswith(b"version https://git-lfs.github.com/spec/v1"),
                        f"hydrate Git LFS asset before running ML CI: {path}")
        configure = configure_command(args.lane, build, weights, platform.machine())
        if args.lane == "gpu":
            require(args.tv_dir is not None, "GPU lane requires --tv-dir (existing eight-file validation layout)")
            tv_dir = args.tv_dir.resolve()
            for name in TV_FILES:
                require((tv_dir / name).is_file(), f"missing integration TV: {tv_dir / name}")
            summary["compute_capability"] = gpu_preflight()
            configure.append(f"-DML_CHEST_VALIDATION_TV_DIR={tv_dir}")
            configure.append("-DML_CHEST_VALIDATION_RUNTIME=")
            env["MLBASED_OUTPUT_DIR"] = str(report / "numerical")
        run(configure, env, report / "configure.log")
        tests = discover(build, args.lane, env)
        summary["tests"] = [test["name"] for test in tests]
        (report / "registrations.json").write_text(json.dumps(tests, indent=2) + "\n", encoding="utf-8")
        targets = build_targets(tests)
        summary["targets"] = targets
        run(["cmake", "--build", str(build), "--parallel", str(args.jobs), "--target", *targets],
            env, report / "build.log")
        if args.lane == "host":
            env = host_test_environment(build, report, env)
        names = set(summary["tests"])
        pattern = "^(" + "|".join(re.escape(name) for name in sorted(names)) + ")$"
        run(["ctest", "--test-dir", str(build), "--no-tests=error", "--verbose",
             "--parallel", "1", "--timeout", str(args.timeout), "-R", pattern,
             "--output-junit", str(report / "ctest.xml")], env, report / "ctest.log")
        check_reports(report, names)
        if args.lane == "gpu":
            binary = build / "cuPHY/test/ml_chest/ml_chest_model_inactive_tests"
            dgl_xml = report / "gtest/dgl-memcheck.xml"
            run(["compute-sanitizer", "--tool", "memcheck", "--error-exitcode", "1", str(binary),
                 "--gtest_filter=MlBasedModelInactiveTest.ActiveFrequencyPlanSiblingsRunThroughDeviceGraphLaunch",
                 f"--gtest_output=xml:{dgl_xml}"], env, report / "dgl-memcheck.log")
            require(dgl_xml.is_file(), "DGL memcheck produced no GoogleTest result")
            executed = check_reports(report, names)
            require(GPU_CASES <= executed,
                    f"missing numerical/Early-HARQ/DGL/sanitizer cases: {sorted(GPU_CASES - executed)}")
        summary["passed"] = True
        print(f"ML ChEst {args.lane} lane PASSED; artifacts: {report}")
        return 0
    except (OSError, RuntimeError, subprocess.CalledProcessError, ET.ParseError, ValueError, KeyError) as error:
        summary["error"] = str(error)
        print(f"ML ChEst {args.lane} lane FAILED: {error}; artifacts: {report}", file=sys.stderr)
        return 1
    finally:
        (report / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
