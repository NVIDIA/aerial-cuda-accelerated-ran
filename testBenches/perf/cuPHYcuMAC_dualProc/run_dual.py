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

"""Run independent cuPHY-only and cuMAC-only Phase 3 benches under MPS.

Input preparation reuses the CPU-only TDD vector and command generator. The actual C++ benches are launched concurrently, each from
an isolated working directory. Static MPS binds the clients to exclusive
partitions; dynamic MPS applies a configurable active-thread cap to each client.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from contextlib import redirect_stdout
import io
import fcntl
import json
import os
from pathlib import Path
import re
import shlex
import signal
import shutil
import subprocess
import sys
import tempfile
import time
import uuid

import yaml


ROOT = Path(__file__).resolve().parent
SDK_ROOT = ROOT.parents[2]
RUNS = Path(os.environ.get("DUAL_RUNS_DIR", ROOT / "runs")).resolve()
CUBB = Path(os.environ.get("cuBB_SDK", "/opt/nvidia/cuBB"))
BENCH = CUBB / "build.aarch64/testBenches/cubb_gpu_test_bench/cubb_gpu_test_bench"
GPU = "0"
GPU_POWER_W: str | None = None
DEFAULT_STATIC_PARTITION_CHUNKS = {"cuphy": 6, "cumac": 1}
DEFAULT_STATIC_SM_COUNTS = {"cuphy": 74, "cumac": 8}
MPS_POLICIES = ("static", "dynamic")
DEFAULT_DYNAMIC_MPS_PERCENTAGES = {"cuphy": 100, "cumac": 100}
DEFAULT_MPS_CLIENT_PRIORITIES = {"cuphy": 0, "cumac": 0}
CUPHY_OUTER_SMS = 74
MODES = ("static", "green")
SUDO = [] if os.geteuid() == 0 else ["sudo"]
EXECUTION_MODES = ("single-container", "split-containers")
USER_NAME = os.environ.get("USER", "user")
DEFAULT_CUPHY_CONTAINER = f"c_aerial_{USER_NAME}_cuphy"
DEFAULT_CUMAC_CONTAINER = f"c_aerial_{USER_NAME}_cumac"
NSYS_CONTAINER_ENV_EXACT = {
    "CUPTI_PROFILE_MODE",
    "CUDA_INJECTION32_PATH",
    "CUDA_INJECTION64_PATH",
    "LD_PRELOAD",
    "NVTX_INJECTION32_PATH",
    "NVTX_INJECTION64_PATH",
    "TRACE_START_IMMEDIATELY",
}
NSYS_CONTAINER_ENV_PREFIXES = ("NSYS_", "NSYSDK_", "QUADD_")

MPS_CLIENT_ENV_KEYS = (
    "CUDA_MPS_SM_PARTITION", "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE",
    "CUDA_MPS_CLIENT_PRIORITY",
    "CUDA_MPS_ENABLE_PER_CTX_DEVICE_MULTIPROCESSOR_PARTITIONING",
)
TIMELINE_ENV_KEYS = (
    "CUBB_TIMELINE_ROLE", "CUBB_TIMELINE_NVIPC_CONFIG", "CUBB_TIMELINE_PREFIX",
    "CUBB_TIMELINE_TIMEOUT_MS", "CUBB_TIMELINE_PUBLISHER_READY_DELAY_MS",
    "CUBB_TIMELINE_DEBUG_TIMESTAMPS", "CUBB_TIMELINE_SKIP_CUMAC_COMPUTE",
    "CUBB_TIMELINE_CUMAC_START_DELAY_US",
)


def _role_values(
    value: object,
    *,
    field: str,
    minimum: int,
    maximum: int | None = None,
) -> dict[str, int]:
    """Validate one YAML mapping containing cuPHY and cuMAC integer values."""
    if not isinstance(value, dict) or set(value) != {"cuphy", "cumac"}:
        raise ValueError(f"outer_mps.{field} must define exactly cuphy and cumac")

    result: dict[str, int] = {}
    for role in ("cuphy", "cumac"):
        role_value = value[role]
        if isinstance(role_value, bool) or not isinstance(role_value, int):
            raise ValueError(f"outer_mps.{field}.{role} must be an integer")
        if role_value < minimum or (
            maximum is not None and role_value > maximum
        ):
            expected = (
                f"{minimum}..{maximum}" if maximum is not None else f">= {minimum}"
            )
            raise ValueError(
                f"outer_mps.{field}.{role} must be in the range {expected}"
            )
        result[role] = role_value
    return result


def load_outer_mps_config(path: Path) -> dict[str, object]:
    """Load the runner-level outer MPS policy from YAML."""
    try:
        with path.open("r", encoding="utf-8") as stream:
            document = yaml.safe_load(stream)
    except OSError as error:
        raise ValueError(f"cannot read outer MPS config {path}: {error}") from error
    except yaml.YAMLError as error:
        raise ValueError(f"invalid YAML in outer MPS config {path}: {error}") from error

    if not isinstance(document, dict):
        raise ValueError("outer MPS config must be a YAML mapping")
    outer_mps = document.get("outer_mps")
    if not isinstance(outer_mps, dict):
        raise ValueError("outer MPS config must contain an outer_mps mapping")

    supported = {
        "policy",
        "static_sm_counts",
        "static_partition_chunks",
        "active_thread_percentage",
        "client_priority",
    }
    unknown = set(outer_mps) - supported
    if unknown:
        raise ValueError(
            "unsupported outer_mps field(s): " + ", ".join(sorted(unknown))
        )

    policy = outer_mps.get("policy", "static")
    if policy not in MPS_POLICIES:
        raise ValueError(
            f"outer_mps.policy must be one of {', '.join(MPS_POLICIES)}"
        )

    return {
        "policy": policy,
        "static_sm_counts": _role_values(
            outer_mps.get("static_sm_counts", DEFAULT_STATIC_SM_COUNTS),
            field="static_sm_counts",
            minimum=1,
        ),
        "static_partition_chunks": _role_values(
            outer_mps.get(
                "static_partition_chunks", DEFAULT_STATIC_PARTITION_CHUNKS
            ),
            field="static_partition_chunks",
            minimum=1,
        ),
        "active_thread_percentage": _role_values(
            outer_mps.get(
                "active_thread_percentage", DEFAULT_DYNAMIC_MPS_PERCENTAGES
            ),
            field="active_thread_percentage",
            minimum=1,
            maximum=100,
        ),
        "client_priority": _role_values(
            outer_mps.get("client_priority", DEFAULT_MPS_CLIENT_PRIORITIES),
            field="client_priority",
            minimum=0,
            maximum=1,
        ),
    }


def add_mps_arguments(
    parser: argparse.ArgumentParser,
    defaults: dict[str, object] | None = None,
) -> None:
    """Add the shared static/dynamic MPS selection to a command parser."""
    values = defaults or {}
    percentages = values.get(
        "active_thread_percentage", DEFAULT_DYNAMIC_MPS_PERCENTAGES
    )
    if not isinstance(percentages, dict):
        raise TypeError("active_thread_percentage defaults must be a mapping")
    priorities = values.get("client_priority", DEFAULT_MPS_CLIENT_PRIORITIES)
    if not isinstance(priorities, dict):
        raise TypeError("client_priority defaults must be a mapping")
    parser.add_argument(
        "--mps-policy",
        "--mps-partitioning",
        dest="mps_policy",
        choices=MPS_POLICIES,
        default=values.get("policy", "static"),
        help=(
            "Select exclusive static SM partitions (default) or dynamic MPS "
            "client caps."
        ),
    )
    parser.add_argument(
        "--cuphy-mps-active-thread-percentage",
        type=int,
        default=percentages["cuphy"],
        help=(
            "Non-exclusive cuPHY active-thread cap in dynamic MPS mode "
            "(default: 100)."
        ),
    )
    parser.add_argument(
        "--cumac-mps-active-thread-percentage",
        type=int,
        default=percentages["cumac"],
        help=(
            "Non-exclusive cuMAC active-thread cap in dynamic MPS mode "
            "(default: 100)."
        ),
    )
    parser.add_argument(
        "--cuphy-mps-client-priority",
        type=int,
        choices=(0, 1),
        default=priorities["cuphy"],
        help=(
            "cuPHY MPS client priority: 0 normal, 1 below normal "
            "(default: YAML value or 0)."
        ),
    )
    parser.add_argument(
        "--cumac-mps-client-priority",
        type=int,
        choices=(0, 1),
        default=priorities["cumac"],
        help=(
            "cuMAC MPS client priority: 0 normal, 1 below normal "
            "(default: YAML value or 0)."
        ),
    )


def validate_mps_arguments(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> None:
    for value, option in (
        (
            args.cuphy_mps_active_thread_percentage,
            "--cuphy-mps-active-thread-percentage",
        ),
        (
            args.cumac_mps_active_thread_percentage,
            "--cumac-mps-active-thread-percentage",
        ),
    ):
        if value <= 0 or value > 100:
            parser.error(f"{option} must be in the range 1..100")
    if args.mps_policy == "static" and (
        args.cuphy_mps_active_thread_percentage
        != DEFAULT_DYNAMIC_MPS_PERCENTAGES["cuphy"]
        or args.cumac_mps_active_thread_percentage
        != DEFAULT_DYNAMIC_MPS_PERCENTAGES["cumac"]
    ):
        parser.error(
            "active-thread percentage overrides require --mps-policy dynamic"
        )
    if args.mps_policy == "static" and (
        args.cuphy_mps_client_priority != 0
        or args.cumac_mps_client_priority != 0
    ):
        parser.error("client-priority overrides require --mps-policy dynamic")


def active_nsys_container_env_keys(env: dict[str, str]) -> tuple[str, ...]:
    """Return profiler injection variables only for an active outer capture."""
    if "NSYS_PROFILING_SESSION_ID" not in env:
        return ()
    return tuple(
        sorted(
            key
            for key in env
            if key in NSYS_CONTAINER_ENV_EXACT
            or key.startswith(NSYS_CONTAINER_ENV_PREFIXES)
        )
    )


def stage_nsys_container_files(container: str, env: dict[str, str]) -> None:
    """Make host-generated profiler configuration visible to docker exec."""
    if "NSYS_PROFILING_SESSION_ID" not in env:
        return
    cuda_config = env.get("QUADD_CUDA_CONFIG")
    if cuda_config is None:
        return
    source = Path(cuda_config)
    if not source.is_file():
        raise RuntimeError(f"Nsight CUDA injection config is missing: {source}")
    run(["docker", "cp", str(source), f"{container}:{cuda_config}"])


def run(
    argv: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    input_text: str | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    print("+", shlex.join(argv), flush=True)
    return subprocess.run(
        argv,
        cwd=cwd,
        env=env,
        input=input_text,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=check,
    )


def validate_container_uid(container: str, container_user: str | None) -> None:
    """Require shared handles to retain the same owner in host and container."""
    result = run([
        "docker", "exec", *(["--user", container_user] if container_user else []),
        container, "id", "-u",
    ])
    try:
        container_uid = int(result.stdout.strip())
    except ValueError as error:
        raise ValueError(f"{container}: could not resolve the workload UID") from error
    host_uid = os.geteuid()
    if container_uid != host_uid:
        raise ValueError(
            f"{container}: workload UID {container_uid} does not match host UID {host_uid}; "
            "shared private MPS and workload handles require the same UID. "
            "Select a matching --container-user or configure the container user."
        )


def role_dir(mode: str, role: str) -> Path:
    return RUNS / mode / role


def config_path(mode: str, role: str) -> Path:
    return ROOT / "configs" / f"{role}_{mode}.yaml"


def container_to_host(path: Path) -> Path:
    """Resolve an SDK-mounted input without assuming identical host paths."""
    try:
        return SDK_ROOT / path.relative_to(CUBB)
    except ValueError:
        return path


def cumac_model_source(mode: str) -> Path:
    """Select the source model from the cuMAC workload YAML."""
    with config_path(mode, "cumac").open("r", encoding="utf-8") as source_file:
        document = yaml.safe_load(source_file)
    model = Path(document["config"]["cumac_options"]["airan"]["model_path"])
    return container_to_host(model if model.is_absolute() else CUBB / "testVectors" / model)


def cuphy_sm_allocation(target: list[int]) -> dict[str, list[int]]:
    """Return channel ranges within the outer cuPHY partition."""
    prach, pdcch, pucch, pdsch, pusch = target
    return {
        "PUSCH": [(CUPHY_OUTER_SMS - pusch) // 8 * 8, pusch],
        "PUCCH": [48, pucch],
        "PRACH": [64, prach],
        "PDSCH": [0, pdsch],
        "PDCCH": [16, pdcch],
    }


def materialize_config(
    mode: str,
    role: str,
    slots: int,
    cells: int | None,
    frequency: int | None,
    cuphy_target: list[int] | None,
    ldpc_algo: int | None,
    debug_mode: str | None,
) -> Path:
    """Write the effective per-run YAML beside its generated vectors."""
    with config_path(mode, role).open("r", encoding="utf-8") as source_file:
        document = yaml.safe_load(source_file)
    config = document["config"]
    config["slots"] = slots
    config["testbench_folder"] = str(BENCH.parent.parent)
    config["testvectors_folder"] = str(CUBB / "testVectors")
    if cells is not None:
        config["start"] = cells
        config["cap"] = cells
    if frequency is not None:
        config["freq"] = frequency
    if mode == "green" and role == "cuphy" and cuphy_target is not None:
        config["target"] = [str(value) for value in cuphy_target]
        allocation = config.setdefault("green_context_sm_alloc", {})
        allocation.update(cuphy_sm_allocation(cuphy_target))
    if role == "cuphy" and ldpc_algo is not None:
        document["override_test_vectors"]["enable_override"] = True
        document["override_test_vectors"]["PUSCH"]["ldpc_algorithm_index"] = (
            ldpc_algo
        )
    if role == "cumac":
        container_work = CUBB / role_dir(mode, role).relative_to(SDK_ROOT)
        model_name = Path(config["cumac_options"]["airan"]["model_path"]).name
        config["cumac_options"]["airan"]["model_path"] = str(
            container_work / model_name
        )
    # Profiling is applied to the launched process, never to input preparation.
    config["debug"] = False
    config["enable_nvprof"] = False

    output = role_dir(mode, role) / "effective_config.yaml"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as output_file:
        yaml.safe_dump(document, output_file, sort_keys=False)
    return output


def stage_cumac_model(mode: str, work: Path) -> None:
    """Refresh a private model and invalidate only its adjacent engine caches."""
    # TensorRT caches next to model_path. Give each cuMAC run its own model
    # copy so it never reads/overwrites a full-GPU or other process's plan.
    source_model = cumac_model_source(mode)
    local_model = work / source_model.name
    if not source_model.is_file():
        raise RuntimeError(f"cuMAC ONNX model is missing: {source_model}")
    model_data = source_model.read_bytes()
    if not local_model.is_file() or local_model.read_bytes() != model_data:
        local_model.write_bytes(model_data)
        cached_plans = [local_model.with_suffix(".engine"),
                        *work.glob(local_model.stem + ".*.engine")]
        for cached_plan in cached_plans:
            cached_plan.unlink(missing_ok=True)


def prepare_vectors(
    mode: str,
    role: str,
    slots: int,
    cells: int,
    effective_config: Path,
) -> list[str]:
    """Generate vectors in a role-local cwd and retain the printed bench argv."""
    work = role_dir(mode, role)
    work.mkdir(parents=True, exist_ok=True)
    with effective_config.open("r", encoding="utf-8") as source_file:
        document = yaml.safe_load(source_file)
    config = document.get("config", {})
    vector_root = Path(config.get("testvectors_folder", CUBB / "testVectors"))
    missing_vectors: list[Path] = []
    for vector_names in config.get("vector_files", {}).values():
        for vector_name in vector_names:
            vector_path = Path(vector_name)
            if not vector_path.is_absolute():
                vector_path = vector_root / vector_path
            vector_path = container_to_host(vector_path)
            if not vector_path.is_file():
                missing_vectors.append(vector_path)
    if missing_vectors:
        formatted = "\n  ".join(str(path) for path in sorted(set(missing_vectors)))
        raise RuntimeError(
            f"{role}/{mode}: required test vectors are missing:\n  {formatted}"
        )
    if role == "cumac":
        stage_cumac_model(mode, work)
    # Import only the CPU generator modules; measure.py/nomig initialize CUDA.
    perf_root = SDK_ROOT / "testBenches/perf"
    if str(perf_root) not in sys.path:
        sys.path.insert(0, str(perf_root))
    from measure.cli import arguments
    from measure.TDD.run import run_TDD

    previous_argv, previous_cwd = sys.argv, Path.cwd()
    generated_output = io.StringIO()
    try:
        sys.argv = ["measure.py", "--yaml", str(effective_config), "--test",
                    "--start", str(cells), "--cap", str(cells),
                    "--slots", str(slots)]
        os.chdir(work)
        with redirect_stdout(generated_output):
            _, measure_args = arguments(detect_gpu=False)
            # The CPU generator needs a ceiling only to preserve requested SM
            # counts. Applied capacity is checked by the native CUDA client.
            runtime_vector_root = measure_args.vfld
            measure_args.vfld = str(container_to_host(Path(runtime_vector_root)))
            run_TDD(measure_args, max(int(value) for value in measure_args.target))
            measure_args.vfld = runtime_vector_root
            prepared_config = vars(measure_args).copy()
            prepared_config.pop("inline_config_obj", None)
            prepared_config.pop("inline_uc_obj", None)
            (work / "prepared_test_config.json").write_text(
                json.dumps(prepared_config, indent=2) + "\n", encoding="utf-8"
            )
    finally:
        sys.argv = previous_argv
        os.chdir(previous_cwd)
    prepare_output = generated_output.getvalue()
    (work / "prepare.log").write_text(prepare_output)
    vector = work / f"vectors-{cells:02d}.yaml"
    if not vector.is_file():
        raise RuntimeError(f"{role}/{mode}: measure.py did not create {vector}")

    # CPU HDF5 reads use host paths; workload vectors use the SDK container mount.
    vector_document = yaml.safe_load(vector.read_text(encoding="utf-8"))

    def runtime_paths(value: object) -> object:
        if isinstance(value, str) and value.startswith(str(SDK_ROOT) + "/"):
            return str(CUBB / Path(value).relative_to(SDK_ROOT))
        if isinstance(value, dict):
            return {key: runtime_paths(item) for key, item in value.items()}
        if isinstance(value, list):
            return [runtime_paths(item) for item in value]
        return value

    vector.write_text(yaml.safe_dump(runtime_paths(vector_document), sort_keys=False), encoding="utf-8")
    command_line = next(
        (
            line
            for line in reversed(prepare_output.splitlines())
            if "cubb_gpu_test_bench/cubb_gpu_test_bench" in line and "-i " in line
        ),
        None,
    )
    if command_line is None:
        raise RuntimeError(f"{role}/{mode}: could not recover C++ command from prepare.log")

    tokens = shlex.split(command_line)
    bench_index = next(index for index, token in enumerate(tokens)
                       if token.endswith("cubb_gpu_test_bench/cubb_gpu_test_bench"))
    argv = tokens[bench_index:]
    argv[0] = str(BENCH)
    if ";" in argv:
        argv = argv[: argv.index(";")]
    for index, token in enumerate(argv):
        if token.startswith(">") or token in (";", "&&"):
            argv = argv[:index]
            break
    input_index = argv.index("-i") + 1
    argv[input_index] = str(CUBB / vector.relative_to(SDK_ROOT))
    (work / "command.txt").write_text(shlex.join(argv) + "\n")
    return argv


def select_run_slots(
    mode: str,
    role: str,
    argv: list[str],
    run_slots: int,
) -> list[str]:
    """Copy a prepared vector with only the requested leading slots."""
    try:
        input_index = argv.index("-i") + 1
    except (ValueError, IndexError) as error:
        raise RuntimeError(f"{role}/{mode}: command has no -i vector") from error

    source = role_dir(mode, role) / Path(argv[input_index]).name
    with source.open("r", encoding="utf-8") as source_file:
        document = yaml.safe_load(source_file)
    slots = document.get("slots")
    slots_per_pattern = document.get("slots_per_pattern")
    if not isinstance(slots, list) or not isinstance(slots_per_pattern, int):
        raise RuntimeError(f"{role}/{mode}: malformed slot vector {source}")
    if run_slots > len(slots):
        raise RuntimeError(
            f"{role}/{mode}: requested {run_slots} slots, but {source} has "
            f"only {len(slots)}"
        )
    if run_slots % slots_per_pattern != 0:
        raise RuntimeError(
            f"{role}/{mode}: --run-slots must be a multiple of "
            f"slots_per_pattern={slots_per_pattern}"
        )

    document["slots"] = slots[:run_slots]
    output = source.with_name(
        f"{source.stem}-first-{run_slots}-slots{source.suffix}"
    )
    with output.open("w", encoding="utf-8") as output_file:
        yaml.safe_dump(document, output_file, sort_keys=False)

    limited_argv = list(argv)
    limited_argv[input_index] = str(CUBB / output.relative_to(SDK_ROOT))
    return limited_argv


def command_slot_count(mode: str, role: str, argv: list[str]) -> int:
    """Return the number of slots in the vector selected by a bench command."""
    try:
        input_index = argv.index("-i") + 1
    except (ValueError, IndexError) as error:
        raise RuntimeError(f"{role}/{mode}: command has no -i vector") from error

    source = role_dir(mode, role) / Path(argv[input_index]).name
    with source.open("r", encoding="utf-8") as source_file:
        slots = yaml.safe_load(source_file).get("slots")
    if not isinstance(slots, list):
        raise RuntimeError(f"{role}/{mode}: malformed slot vector {source}")
    return len(slots)


def command_cell_count(mode: str, role: str, argv: list[str]) -> int:
    """Read the total cell count, not the number of cuMAC vector files."""
    try:
        vector_name = Path(argv[argv.index("-i") + 1]).name
    except (ValueError, IndexError) as error:
        raise ValueError(f"{role}/{mode}: command has no -i vector") from error
    source = role_dir(mode, role) / vector_name
    document = yaml.safe_load(source.read_text(encoding="utf-8"))
    cells = document.get("cells") if isinstance(document, dict) else None
    if isinstance(cells, bool) or not isinstance(cells, int) or cells <= 0:
        raise ValueError(f"{role}/{mode}: {source} must declare a positive integer cells count")
    return cells


def command_ldpc_algorithm(mode: str, argv: list[str]) -> int | None:
    """Read the decoder override from the exact cuPHY vector being executed.

    None means that the vector leaves the decoder selection to its test-vector
    defaults; a CLI default or a stale effective_config.yaml is not evidence of
    an applied decoder override.
    """
    try:
        vector_name = Path(argv[argv.index("-i") + 1]).name
    except (ValueError, IndexError) as error:
        raise ValueError(f"cuphy/{mode}: command has no -i vector") from error
    source = role_dir(mode, "cuphy") / vector_name
    document = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError(f"cuphy/{mode}: malformed slot vector {source}")
    overrides = document.get("override_test_vectors", {})
    if not isinstance(overrides, dict):
        raise ValueError(f"cuphy/{mode}: override_test_vectors must be a mapping")
    enabled = overrides.get("enable_override", False)
    if isinstance(enabled, str):
        # Native boolean words are matched before numeric whitespace trimming.
        normalized = enabled.lower()
        numeric = normalized.strip(" \t\r\n\f\v")
        if normalized in ("true", "false"):
            enabled = normalized == "true"
        elif re.fullmatch(r"[+-]?[0-9]+", numeric):
            digits = numeric.lstrip("+-")
            if len(digits) > 1 and digits.startswith("0"):
                raise ValueError(f"cuphy/{mode}: enable_override must not use ambiguous leading zeros")
            enabled = int(numeric, 10)
        else:
            raise ValueError(f"cuphy/{mode}: enable_override must be a boolean or decimal integer")
    if not isinstance(enabled, (bool, int)) or not -(1 << 31) <= enabled < (1 << 31):
        raise ValueError(f"cuphy/{mode}: enable_override must be a boolean or signed 32-bit integer")
    if not enabled:
        return None
    pusch = overrides.get("PUSCH", {})
    if not isinstance(pusch, dict):
        raise ValueError(f"cuphy/{mode}: PUSCH overrides must be a mapping")
    algorithm = pusch.get("ldpc_algorithm_index")
    if algorithm is None:
        return None
    if isinstance(algorithm, bool) or not isinstance(algorithm, int) or not -1 <= algorithm <= 65535:
        raise ValueError(f"cuphy/{mode}: ldpc_algorithm_index must be -1 or an integer in 0..65535")
    return None if algorithm == -1 else algorithm


def validate_prepared_target(mode: str, argv: list[str], target: list[int]) -> None:
    """Reject target overrides that differ from the selected vector's ranges."""
    try:
        vector_name = Path(argv[argv.index("-i") + 1]).name
    except (ValueError, IndexError) as error:
        raise ValueError(f"cuphy/{mode}: command has no -i vector") from error
    source = role_dir(mode, "cuphy") / vector_name
    document = yaml.safe_load(source.read_text(encoding="utf-8"))
    allocation = document.get("green_context_sm_alloc") if isinstance(document, dict) else None
    if not isinstance(allocation, dict) or any(
        allocation.get(channel) != region
        for channel, region in cuphy_sm_allocation(target).items()
    ):
        raise ValueError(
            f"--cuphy-target conflicts with the selected {mode} vector's SM allocation; "
            "prepare fresh inputs without --skip-prepare to change the target"
        )


def execution_git_commit() -> str | None:
    """Capture the execution checkout revision; packaged sources may lack Git."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=SDK_ROOT,
            capture_output=True, text=True, check=False,
        )
    except OSError:
        return None
    return result.stdout.strip() if result.returncode == 0 else None


class GpuSettings:
    def __init__(self, container: str | None = None, *, restore_gpu_clocks: str | None = None) -> None:
        self.restore_gpu_clocks = restore_gpu_clocks
        self.clock: str | None = None
        self.power: str | None = None
        self.container = container

    def command(self, argv: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
        prefix = (
            ["docker", "exec", self.container]
            if self.container is not None
            else []
        )
        return run([*prefix, *argv], check=check)

    def apply(self, frequency_mhz: int | None) -> None:
        if frequency_mhz is None and GPU_POWER_W is None:
            return
        if frequency_mhz is not None and self.restore_gpu_clocks is None:
            raise ValueError("a frequency override requires the prior --restore-gpu-clocks setting")
        result = self.command(
            [
                "nvidia-smi",
                "-i",
                GPU,
                "--query-gpu=power.limit",
                "--format=csv,noheader,nounits",
            ]
        )
        fields = [field.strip() for field in result.stdout.strip().split(",")]
        if len(fields) != 1:
            raise RuntimeError(f"Could not capture GPU settings: {result.stdout}")
        self.power = fields[0]
        if frequency_mhz is not None:
            # Current frequency is a sample, not the configured lock range.
            self.clock = self.restore_gpu_clocks
            self.command([*SUDO, "nvidia-smi", "-i", GPU, "-lgc", str(frequency_mhz)])
        if GPU_POWER_W is not None:
            self.command([*SUDO, "nvidia-smi", "-i", GPU, "-pl", GPU_POWER_W])

    def restore(self) -> None:
        if self.clock is not None:
            self.command(
                [*SUDO, "nvidia-smi", "-i", GPU,
                 *(["-rgc"] if self.clock == "reset" else ["-lgc", self.clock])],
                check=False,
            )
        if self.power is not None and GPU_POWER_W is not None:
            self.command(
                [*SUDO, "nvidia-smi", "-i", GPU, "-pl", self.power],
                check=False,
            )


class MpsController:
    """Own one MPS daemon and describe the policy applied to each client."""

    def __init__(
        self,
        shared_filesystem: bool = False,
        container: str | None = None,
        container_user: str | None = None,
        metadata_path: Path | None = None,
        *,
        policy: str = "static",
        active_thread_percentages: dict[str, int] | None = None,
        client_priorities: dict[str, int] | None = None,
        static_partition_chunks: dict[str, int] | None = None,
        static_sm_counts: dict[str, int] | None = None,
        source_config: Path | None = None,
    ) -> None:
        if policy not in MPS_POLICIES:
            raise ValueError(
                f"Unsupported MPS policy {policy!r}; expected one of {MPS_POLICIES}"
            )
        percentages = dict(
            active_thread_percentages or DEFAULT_DYNAMIC_MPS_PERCENTAGES
        )
        if set(percentages) != {"cuphy", "cumac"}:
            raise ValueError(
                "Dynamic MPS percentages must define exactly cuphy and cumac"
            )
        if any(value <= 0 or value > 100 for value in percentages.values()):
            raise ValueError("Dynamic MPS percentages must be in the range 1..100")
        priorities = dict(client_priorities or DEFAULT_MPS_CLIENT_PRIORITIES)
        if set(priorities) != {"cuphy", "cumac"}:
            raise ValueError("MPS client priorities must define exactly cuphy and cumac")
        if any(value not in (0, 1) for value in priorities.values()):
            raise ValueError(
                "MPS client priorities must be 0 (normal) or 1 (below normal)"
            )

        shared_root = "/var/lock" if shared_filesystem else None
        self.base = Path(
            tempfile.mkdtemp(prefix="phase3_dual_mps_", dir=shared_root)
        )
        self.pipe = self.base / "pipe"
        self.log = self.base / "log"
        self.pipe.mkdir()
        self.log.mkdir()
        self.env = os.environ.copy()
        # Never inherit a client policy from the shell into the daemon. Static
        # and dynamic client settings are added explicitly immediately before
        # each process starts.
        for key in (*MPS_CLIENT_ENV_KEYS, *TIMELINE_ENV_KEYS):
            self.env.pop(key, None)
        self.env.update(
            {
                "CUDA_VISIBLE_DEVICES": GPU,
                "CUDA_MPS_PIPE_DIRECTORY": str(self.pipe),
                "CUDA_MPS_LOG_DIRECTORY": str(self.log),
            }
        )
        self.policy = policy
        self.active_thread_percentages = percentages
        self.client_priorities = priorities
        self.static_partition_chunks = dict(
            static_partition_chunks or DEFAULT_STATIC_PARTITION_CHUNKS
        )
        self.static_sm_counts = dict(
            static_sm_counts or DEFAULT_STATIC_SM_COUNTS
        )
        for role_values, name in (
            (self.static_partition_chunks, "static partition chunks"),
            (self.static_sm_counts, "static SM counts"),
        ):
            if set(role_values) != {"cuphy", "cumac"}:
                raise ValueError(f"{name} must define exactly cuphy and cumac")
            if any(value <= 0 for value in role_values.values()):
                raise ValueError(f"{name} must be positive")
        self.partitions: dict[str, str] = {}
        self.container = container
        self.container_user = container_user
        self.metadata_path = metadata_path or (RUNS / "partition_metadata.json")
        if source_config is None:
            self.source_config = None
        else:
            resolved_config = source_config.resolve()
            try:
                self.source_config = resolved_config.relative_to(SDK_ROOT)
            except ValueError:
                self.source_config = source_config
        self.gpu_uuid: str | None = None
        self.started = False

    def command(
        self,
        argv: list[str],
        *,
        input_text: str | None = None,
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        if self.container is None:
            return run(
                argv,
                env=self.env,
                input_text=input_text,
                check=check,
            )
        docker_env = [
            argument
            for key in (
                "CUDA_VISIBLE_DEVICES",
                "CUDA_MPS_PIPE_DIRECTORY",
                "CUDA_MPS_LOG_DIRECTORY",
            )
            for argument in ("--env", f"{key}={self.env[key]}")
        ]
        return run(
            [
                "docker",
                "exec",
                *(["--interactive"] if input_text is not None else []),
                *(
                    ["--user", self.container_user]
                    if self.container_user is not None
                    else []
                ),
                *docker_env,
                self.container,
                "env",
                "-u",
                "CUDA_MPS_SM_PARTITION",
                "-u",
                "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE",
                "-u",
                "CUDA_MPS_CLIENT_PRIORITY",
                *argv,
            ],
            input_text=input_text,
            check=check,
        )

    def control(self, command: str, *, check: bool = True) -> str:
        result = self.command(
            ["nvidia-cuda-mps-control"],
            input_text=command + "\n",
            check=check,
        )
        return result.stdout

    def client_environment(self, role: str) -> dict[str, str]:
        """Return the MPS policy variables required by one client process."""
        if role not in ("cuphy", "cumac"):
            raise ValueError(f"Unknown MPS client role: {role}")
        if self.policy == "static":
            try:
                partition = self.partitions[role]
            except KeyError as error:
                raise RuntimeError(
                    "Static MPS partitions have not been created"
                ) from error
            return {"CUDA_MPS_SM_PARTITION": partition}
        return {
            "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE": str(
                self.active_thread_percentages[role]
            ),
            "CUDA_MPS_CLIENT_PRIORITY": str(self.client_priorities[role]),
        }

    def client_description(self, role: str) -> str:
        if self.policy == "static":
            return f"static_partition={self.partitions[role]}"
        return (
            "dynamic_active_thread_cap="
            f"{self.active_thread_percentages[role]}% "
            f"client_priority={self.client_priorities[role]}"
        )

    def summary(self) -> dict[str, object]:
        return {
            "policy": self.policy,
            "gpu_uuid": self.gpu_uuid,
            "partition_ids": dict(self.partitions),
            "active_thread_percentage_caps": (
                dict(self.active_thread_percentages)
                if self.policy == "dynamic"
                else None
            ),
            "client_priorities": (
                dict(self.client_priorities)
                if self.policy == "dynamic"
                else None
            ),
            "static_sm_counts": (
                dict(self.static_sm_counts)
                if self.policy == "static"
                else None
            ),
            "static_partition_chunks": (
                dict(self.static_partition_chunks)
                if self.policy == "static"
                else None
            ),
            "source_config": (
                str(self.source_config) if self.source_config is not None else None
            ),
            "exclusive_sm_partitions": self.policy == "static",
            "active_thread_percentage_is_nonexclusive_cap": (
                self.policy == "dynamic"
            ),
            "active_thread_percentage_is_driver_rounded": (
                self.policy == "dynamic"
            ),
        }

    def start(self) -> None:
        daemon_command = ["nvidia-cuda-mps-control", "-d"]
        if self.policy == "static":
            daemon_command.append("-S")
        self.command(daemon_command)
        self.started = True
        time.sleep(0.5)
        uuid_result = self.command(
            [
                "nvidia-smi",
                "-i",
                GPU,
                "--query-gpu=uuid",
                "--format=csv,noheader",
            ]
        )
        gpu_uuid = uuid_result.stdout.strip()
        self.gpu_uuid = gpu_uuid

        listing: str | None = None
        default_percentage: str | None = None
        if self.policy == "static":
            # Create the 8-SM partition first, then consume all six remaining
            # chunks. Static mode ignores active-thread percentage settings.
            for role in ("cumac", "cuphy"):
                output = self.control(
                    "sm_partition add "
                    f"{gpu_uuid} {self.static_partition_chunks[role]}"
                )
                match = re.search(r"Partition\s+(\S+)\s+created", output)
                if match is None:
                    raise RuntimeError(
                        f"Could not parse {role} partition ID from: {output}"
                    )
                self.partitions[role] = match.group(1)

            listing = self.control("lspart")
            for role, sm_count in self.static_sm_counts.items():
                if not re.search(
                    rf"\s{sm_count}\s+(?:No|\d+)\s*$", listing, re.MULTILINE
                ):
                    raise RuntimeError(
                        "Static MPS did not expose the expected "
                        f"{role} {sm_count}-SM partition"
                    )
        else:
            # Keep the daemon/server ceiling at its normal 100%. Each client
            # receives its own lower (or equal) cap before CUDA initializes.
            default_percentage = self.control(
                "get_default_active_thread_percentage"
            ).strip()

        metadata = {
            "mps_policy": self.policy,
            "gpu_uuid": gpu_uuid,
            "partition_ids": dict(self.partitions),
            "partition_chunks": (
                dict(self.static_partition_chunks)
                if self.policy == "static"
                else None
            ),
            "static_sm_counts": (
                dict(self.static_sm_counts)
                if self.policy == "static"
                else None
            ),
            "active_thread_percentage_caps": (
                dict(self.active_thread_percentages)
                if self.policy == "dynamic"
                else None
            ),
            "client_priorities": (
                dict(self.client_priorities)
                if self.policy == "dynamic"
                else None
            ),
            "daemon_default_active_thread_percentage": default_percentage,
            "exclusive_sm_partitions": self.policy == "static",
            "active_thread_percentage_is_nonexclusive_cap": (
                self.policy == "dynamic"
            ),
            "active_thread_percentage_is_driver_rounded": (
                self.policy == "dynamic"
            ),
            "source_config": (
                str(self.source_config) if self.source_config is not None else None
            ),
            "mps_pipe_directory": str(self.pipe),
            "mps_log_directory": str(self.log),
            "lspart": listing,
        }
        self.metadata_path.parent.mkdir(parents=True, exist_ok=True)
        self.metadata_path.write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        if listing is not None:
            print(listing, end="")
        else:
            print(
                "Dynamic MPS client caps: "
                f"cuPHY={self.active_thread_percentages['cuphy']}%, "
                f"cuMAC={self.active_thread_percentages['cumac']}% "
                "(non-exclusive); client priorities: "
                f"cuPHY={self.client_priorities['cuphy']}, "
                f"cuMAC={self.client_priorities['cumac']}"
            )

    def stop(self) -> None:
        if self.started:
            result = self.command(
                ["nvidia-cuda-mps-control"], input_text="quit\n", check=False
            )
            if result.returncode != 0:
                raise RuntimeError(
                    "Failed to stop the private MPS daemon; its recovery handles "
                    f"are preserved at {self.base}: {result.stdout.strip()}"
                )
            self.started = False
        shutil.rmtree(self.base, ignore_errors=True)


def process_start_time(pid: int) -> str:
    """Linux process identity; the command name may contain spaces or ')'."""
    return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]


def run_owned_process(record_path: Path, token: str, argv: list[str]) -> None:
    """Publish a private process group before replacing the worker.

    The reserved handle also cancels a Docker launch that has not started yet.
    Locking prevents cancellation from racing with publication of the PID.
    """
    if os.getsid(0) != os.getpid():
        os.setsid()
    pid = os.getpid()
    with record_path.open("r+", encoding="utf-8") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        reservation = json.load(stream)
        if reservation != {"token": token, "state": "pending"}:
            raise RuntimeError("workload launch was cancelled or ownership changed")
        stream.seek(0)
        json.dump({"pid": pid, "start_time": process_start_time(pid),
                   "token": token, "state": "running"}, stream)
        stream.truncate()
        stream.flush()
    os.execvpe(argv[0], argv, os.environ)


def signal_owned_process(record_path: Path, token: str, signum: int) -> None:
    """Signal only the recorded workload, never a reused PID or another run."""
    try:
        stream = record_path.open("r+", encoding="utf-8")
    except FileNotFoundError:
        return
    with stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        record = json.load(stream)
        if record.get("token") != token:
            raise RuntimeError("workload ownership token does not match")
        if record.get("state") in ("pending", "cancelled"):
            stream.seek(0)
            json.dump({"token": token, "state": "cancelled"}, stream)
            stream.truncate()
            stream.flush()
            return
        pid = int(record["pid"])
        try:
            if process_start_time(pid) != record["start_time"]:
                raise RuntimeError("workload PID has been reused; refusing to signal")
            if os.getpgid(pid) != pid:
                raise RuntimeError("workload no longer owns its process group")
            os.killpg(pid, signum)
        except (ProcessLookupError, FileNotFoundError):
            return


def launch_pair(
    mode: str,
    mps: MpsController,
    commands: dict[tuple[str, str], list[str]],
    prepare_slots: int | None,
    timeout: int,
    cells: int,
    frequency: int | None,
    cuphy_target: list[int] | None,
    ldpc_algo: int | None,
    debug_mode: str | None,
    enable_nvprof: bool,
    nsys_capture_range_count: int,
    timeline_sync: bool,
    timeline_debug_timestamps: bool,
    cumac_start_delay_us: int,
    power_iterations: int | None,
    setup_once: bool,
    execution_mode: str,
    cuphy_container: str,
    cumac_container: str,
    run_slots: int,
    container_user: str | None,
    nsys_profile_role: str,
    nsys_secondary_nvtx_role: str,
    nsys_cuda_trace_scope: str,
    nsys_bin: str,
    nsys_gpu_metrics: bool,
    nsys_gpu_metrics_role: str,
    nsys_gpu_metrics_set: str,
    nsys_cuda_event_trace: bool,
) -> dict[str, int]:
    execution_revision = execution_git_commit()
    processes: dict[str, tuple[subprocess.Popen[bytes], object]] = {}
    nsys_profile_bases: dict[str, str] = {}
    timeline_prefix = "cubbtl_" + uuid.uuid4().hex[:24]
    containers = {"cuphy": cuphy_container, "cumac": cumac_container}
    run_kind = "power" if power_iterations is not None else "latency"
    artifact_suffix = (
        f"-split-{run_kind}"
        if execution_mode == "split-containers"
        else ""
    )
    buffer_paths: dict[str, Path] = {}
    owned: dict[str, tuple[Path, str]] = {}
    failed_cleanup: set[str] = set()

    def stop_owned(role: str, signum: int) -> None:
        record_path, token = owned[role]
        # docker exec can take a moment to publish the in-container PID.
        ready_deadline = time.monotonic() + 3
        while not record_path.exists() and time.monotonic() < ready_deadline:
            if processes[role][0].poll() is not None:
                break
            time.sleep(0.02)
        if execution_mode == "split-containers":
            container_record = CUBB / record_path.relative_to(SDK_ROOT)
            subprocess.run(
                ["docker", "exec",
                 *(["--user", container_user] if container_user else []),
                 containers[role], "python3",
                 str(CUBB / Path(__file__).resolve().relative_to(SDK_ROOT)),
                 "--_signal", str(container_record), token, str(signum)],
                check=True, timeout=10,
            )
        else:
            signal_owned_process(record_path, token, signum)

    def stop_roles(roles: Iterable[str], signum: int) -> None:
        # One failed Docker command or ownership check must not prevent the
        # other role from receiving its shutdown signal.
        for role in roles:
            try:
                stop_owned(role, signum)
                failed_cleanup.discard(role)
            except Exception as error:
                failed_cleanup.add(role)
                print(f"WARNING: failed to stop owned {role} workload: {error}",
                      file=sys.stderr, flush=True)

    try:
        for role in ("cuphy", "cumac"):
            work = role_dir(mode, role)
            container_work = CUBB / work.relative_to(SDK_ROOT)
            env = mps.env.copy()
            env.update(mps.client_environment(role))
            env.update(
                {
                    "AERIAL_LOG_PATH": (
                        str(container_work)
                        if execution_mode == "split-containers"
                        else str(work)
                    ),
                }
            )
            if timeline_sync:
                env.update(
                    {
                        "CUBB_TIMELINE_ROLE": (
                            "publisher" if role == "cuphy" else "subscriber"
                        ),
                        "CUBB_TIMELINE_NVIPC_CONFIG": str(
                            CUBB
                            / "testBenches/cubb_gpu_test_bench/timeline_nvipc.yaml"
                        ),
                        "CUBB_TIMELINE_PREFIX": timeline_prefix,
                        "CUBB_TIMELINE_TIMEOUT_MS": str(timeout * 1000),
                    }
                )
                if role == "cuphy":
                    env["CUBB_TIMELINE_PUBLISHER_READY_DELAY_MS"] = "2000"
                elif cumac_start_delay_us > 0:
                    env["CUBB_TIMELINE_CUMAC_START_DELAY_US"] = str(
                        cumac_start_delay_us
                    )
                if timeline_debug_timestamps:
                    env["CUBB_TIMELINE_DEBUG_TIMESTAMPS"] = "1"
            buffer_path = work / f"buffer-{cells}{artifact_suffix}.txt"
            buffer_paths[role] = buffer_path
            argv = list(commands[(mode, role)])
            if timeline_sync and role == "cumac":
                argv = [token for token in argv if token != "--R"]
            if power_iterations is not None:
                for option in ("-P", "-W"):
                    if option in argv:
                        option_index = argv.index(option)
                        del argv[option_index : option_index + 2]
                argv.extend(["-P", str(power_iterations), "-W", "0"])
            if setup_once and "--O" not in argv:
                argv.append("--O")
            primary_profile_role = (
                nsys_profile_role == "both" or nsys_profile_role == role
            )
            secondary_nvtx_role = nsys_secondary_nvtx_role == role
            profile_role = primary_profile_role or secondary_nvtx_role
            collect_gpu_metrics = (
                nsys_gpu_metrics
                and primary_profile_role
                and (nsys_gpu_metrics_role == "both" or nsys_gpu_metrics_role == role)
            )
            if enable_nvprof and debug_mode == "nsys" and primary_profile_role:
                # Restrict Nsight collection to the timed pattern-run region.
                # For a combined system-wide capture only the directly profiled
                # role emits the CUDA Profiler API start/stop markers.
                if "-v" not in argv:
                    argv.append("-v")
            if (
                debug_mode == "nsys"
                and profile_role
                and (role == "cuphy" or execution_mode == "split-containers")
            ):
                profile_kind = "nvtx" if secondary_nvtx_role else "cuda"
                profile_name = (
                    f"nsys_{role}_{profile_kind}_two_container_"
                    f"{os.getpid()}_{int(time.time())}"
                )
                target_user_prefix: list[str] = []
                if execution_mode == "split-containers":
                    host_profile_base = work / profile_name
                    profile_base = container_work / profile_name
                    sudo_prefix = (
                        ["sudo", "-n", "-E"]
                        if (
                            not secondary_nvtx_role
                            and (nsys_cuda_trace_scope == "system-wide" or collect_gpu_metrics)
                        )
                        else []
                    )
                    # Device metrics require an elevated profiler. Keep the target
                    # workload under the container user so it connects to the same
                    # MPS daemon and Nsight can inject CUDA/NVTX tracing correctly.
                    if sudo_prefix:
                        user_result = run(
                            [
                                "docker",
                                "exec",
                                *(
                                    ["--user", container_user]
                                    if container_user is not None
                                    else []
                                ),
                                containers[role],
                                "id",
                                "-un",
                            ]
                        )
                        target_user = user_result.stdout.strip()
                        if not target_user:
                            raise RuntimeError(
                                f"Could not resolve the Nsight target user for {containers[role]}"
                            )
                        target_user_prefix = [f"--run-as={target_user}"]
                else:
                    host_profile_base = Path("/tmp") / (
                        f"cubb_nsys_cuphy_{os.getpid()}_{int(time.time())}"
                    )
                    profile_base = host_profile_base
                    sudo_prefix = [*SUDO, "-n", "-E"] if SUDO else []
                nsys_profile_bases[role] = str(host_profile_base)
                profiler_options = [
                    *sudo_prefix,
                    nsys_bin,
                    "profile",
                    "--force-overwrite=true",
                    "--resolve-symbols=false",
                    "-o",
                    str(profile_base),
                    "--cpuctxsw",
                    (
                        "none"
                        if execution_mode == "split-containers"
                        else "system-wide"
                    ),
                    "--sample",
                    "none",
                    *(
                        [f"--cuda-trace-scope={nsys_cuda_trace_scope}"]
                        if not secondary_nvtx_role
                        else []
                    ),
                    *(
                        [
                            "--capture-range",
                            "cudaProfilerApi",
                            "--capture-range-end",
                            f"repeat:{nsys_capture_range_count}:defer",
                        ]
                        if enable_nvprof and not secondary_nvtx_role
                        else []
                    ),
                    "--trace",
                    (
                        "nvtx"
                        if secondary_nvtx_role
                        else (
                            "cuda,nvtx"
                            if nsys_cuda_trace_scope == "system-wide"
                            else "cuda-sw,nvtx"
                        )
                    ),
                ]
                if not secondary_nvtx_role:
                    if nsys_cuda_event_trace:
                        profiler_options.append("--cuda-event-trace=true")
                    profiler_options.extend(["--cuda-graph-trace", "node"])
                if collect_gpu_metrics:
                    profiler_options.extend(
                        [
                            "--gpu-metrics-devices",
                            GPU,
                            "--gpu-metrics-set",
                            nsys_gpu_metrics_set,
                            "--gpu-metrics-frequency",
                            "20000",
                        ]
                    )
                if execution_mode != "split-containers" and not collect_gpu_metrics:
                    profiler_options.extend([
                        "--gpu-metrics-devices",
                        GPU,
                    ])
                argv = [*profiler_options, *target_user_prefix, *argv]
            token = uuid.uuid4().hex
            record_path = work / f".workload-{role}-{token}.json"
            record_path.write_text(json.dumps({"token": token, "state": "pending"}), encoding="utf-8")
            record_path.chmod(0o600)
            owned[role] = (record_path, token)
            worker_record = (
                CUBB / record_path.relative_to(SDK_ROOT)
                if execution_mode == "split-containers" else record_path
            )
            worker_script = (
                CUBB / Path(__file__).resolve().relative_to(SDK_ROOT)
                if execution_mode == "split-containers" else Path(__file__).resolve()
            )
            argv = ["python3", str(worker_script), "--_worker", str(worker_record), token, *argv]
            if execution_mode == "split-containers":
                stage_nsys_container_files(containers[role], env)
                unset_variables = [
                    key for key in (*MPS_CLIENT_ENV_KEYS, *TIMELINE_ENV_KEYS)
                    if key not in env
                ]
                container_env_keys = (
                    "CUDA_VISIBLE_DEVICES",
                    "CUDA_MPS_PIPE_DIRECTORY",
                    "CUDA_MPS_LOG_DIRECTORY",
                    "CUDA_MPS_SM_PARTITION",
                    "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE",
                    "CUDA_MPS_CLIENT_PRIORITY",
                    "AERIAL_LOG_PATH",
                    "CUBB_TIMELINE_ROLE",
                    "CUBB_TIMELINE_NVIPC_CONFIG",
                    "CUBB_TIMELINE_PREFIX",
                    "CUBB_TIMELINE_TIMEOUT_MS",
                    "CUBB_TIMELINE_PUBLISHER_READY_DELAY_MS",
                    "CUBB_TIMELINE_DEBUG_TIMESTAMPS",
                    "CUBB_TIMELINE_SKIP_CUMAC_COMPUTE",
                    "CUBB_TIMELINE_CUMAC_START_DELAY_US",
                ) + active_nsys_container_env_keys(env)
                docker_env = [
                    argument
                    for key in container_env_keys
                    if key in env
                    for argument in ("--env", f"{key}={env[key]}")
                ]
                argv = [
                    "docker",
                    "exec",
                    *(
                        ["--user", container_user]
                        if container_user is not None
                        else []
                    ),
                    "--workdir",
                    str(container_work),
                    *docker_env,
                    containers[role],
                    "env",
                    *[argument for key in unset_variables for argument in ("-u", key)],
                    *argv,
                ]
            print(
                f"launch {mode}/{role}: {mps.client_description(role)}"
                " container="
                f"{containers[role] if execution_mode == 'split-containers' else 'current'}\n"
                f"  {shlex.join(argv)}",
                flush=True,
            )
            output = open(buffer_path, "wb")
            try:
                process = subprocess.Popen(
                    argv, cwd=work, env=env, stdout=output,
                    stderr=subprocess.STDOUT, start_new_session=True,
                )
            except BaseException:
                output.close()
                raise
            processes[role] = (process, output)
            if role == "cuphy" and timeline_sync:
                # Let the publisher create the endpoint. It also waits after nvIPC
                # initialization so the subscriber can complete its connection.
                time.sleep(0.2)

    except BaseException:
        stop_roles(processes, signal.SIGKILL)
        for process, output in processes.values():
            try:
                if process.poll() is None:
                    process.kill()
                process.wait(timeout=10)
            except Exception as error:
                print(f"WARNING: failed to reap workload launcher: {error}", file=sys.stderr)
            finally:
                output.close()
        for role, (record_path, _) in owned.items():
            if role not in failed_cleanup:
                record_path.unlink(missing_ok=True)
        raise

    results: dict[str, int] = {}
    pending = set(processes)
    deadline = time.monotonic() + timeout
    stop_reason: str | None = None
    try:
        while pending:
            for role in list(pending):
                return_code = processes[role][0].poll()
                if return_code is None:
                    continue
                results[role] = return_code
                pending.remove(role)
                if return_code != 0 and stop_reason is None:
                    stop_reason = f"{role} exited with status {return_code}"

            if stop_reason is not None or not pending:
                break
            if time.monotonic() >= deadline:
                stop_reason = (
                    "timeout waiting for " + ", ".join(sorted(pending))
                )
                break
            time.sleep(0.1)

        if pending:
            print(
                f"WARNING: {stop_reason}; terminating the paired workloads",
                file=sys.stderr,
                flush=True,
            )
            stop_roles(pending, signal.SIGTERM)

            terminate_deadline = time.monotonic() + 10
            while pending and time.monotonic() < terminate_deadline:
                for role in list(pending):
                    return_code = processes[role][0].poll()
                    if return_code is not None:
                        results[role] = return_code
                        pending.remove(role)
                if pending:
                    time.sleep(0.1)

            stop_roles(pending, signal.SIGKILL)
            for role in pending:
                processes[role][0].kill()
            for role in list(pending):
                results[role] = processes[role][0].wait()
                pending.remove(role)
    except BaseException:
        stop_roles([role for role, (process, _) in processes.items()
                    if process.poll() is None], signal.SIGTERM)
        for role, (process, _) in processes.items():
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                stop_roles([role], signal.SIGKILL)
                process.kill()
                process.wait()
        raise
    finally:
        for _, output in processes.values():
            output.close()
        for role, (record_path, _) in owned.items():
            if role not in failed_cleanup:
                record_path.unlink(missing_ok=True)

    if failed_cleanup:
        raise RuntimeError("failed to stop owned workloads: " + ", ".join(sorted(failed_cleanup)))

    summary = {
        "mode": mode,
        "execution_git_commit": execution_revision,
        # Keep "slots" as the executed-count compatibility field used by
        # existing analysis scripts.  The explicit fields avoid conflating
        # vector preparation with the number of slots selected for this run.
        "slots": run_slots,
        "prepare_slots": prepare_slots,
        "run_slots": run_slots,
        "cells": cells,
        "frequency_mhz": frequency,
        "cuphy_target": cuphy_target,
        "ldpc_algorithm_index": ldpc_algo,
        "debug_mode": debug_mode,
        "enable_nvprof": enable_nvprof,
        "nsys_capture_range_count": (
            nsys_capture_range_count if enable_nvprof else None
        ),
        "nsys_profile_role": nsys_profile_role,
        "nsys_secondary_nvtx_role": nsys_secondary_nvtx_role,
        "nsys_cuda_trace_scope": nsys_cuda_trace_scope,
        "nsys_bin": nsys_bin,
        "nsys_gpu_metrics": nsys_gpu_metrics,
        "nsys_gpu_metrics_role": nsys_gpu_metrics_role if nsys_gpu_metrics else None,
        "nsys_gpu_metrics_set": nsys_gpu_metrics_set if nsys_gpu_metrics else None,
        "nsys_cuda_event_trace": nsys_cuda_event_trace,
        "timeline_sync": timeline_sync,
        "timeline_debug_timestamps": timeline_debug_timestamps,
        "cumac_start_delay_us": cumac_start_delay_us,
        "timeline_skip_cumac_compute": (
            mps.env.get("CUBB_TIMELINE_SKIP_CUMAC_COMPUTE") == "1"
        ),
        "timeline_prefix": timeline_prefix if timeline_sync else None,
        "power_iterations": power_iterations,
        "setup_once": setup_once,
        "execution_mode": execution_mode,
        "containers": containers if execution_mode == "split-containers" else None,
        "container_user": (
            container_user if execution_mode == "split-containers" else None
        ),
        "nsys_profile_bases": nsys_profile_bases,
        "return_codes": results,
        "mps_policy": mps.policy,
        "mps_active_thread_percentage_caps": (
            dict(mps.active_thread_percentages)
            if mps.policy == "dynamic"
            else None
        ),
        "mps_client_priorities": (
            dict(mps.client_priorities) if mps.policy == "dynamic" else None
        ),
        "mps": mps.summary(),
        # Keep the original field for consumers of static-run summaries.
        "partition_ids": dict(mps.partitions),
        "buffers": {
            role: str(buffer_paths[role]) for role in ("cuphy", "cumac")
        },
    }
    (RUNS / mode / "run_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    if execution_mode == "split-containers":
        (RUNS / mode / f"run_summary_split_{run_kind}.json").write_text(
            json.dumps(summary, indent=2) + "\n"
        )
    return results


def main() -> int:
    global RUNS, CUBB, BENCH, GPU, GPU_POWER_W, CUPHY_OUTER_SMS

    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--mps-config", type=Path)
    config_args, _ = config_parser.parse_known_args()
    try:
        outer_mps_config = (
            load_outer_mps_config(config_args.mps_config)
            if config_args.mps_config is not None
            else {}
        )
    except ValueError as error:
        config_parser.error(str(error))

    parser = argparse.ArgumentParser()
    parser.add_argument("--sdk-dir", type=Path, default=CUBB,
                        help="SDK mount visible in the workload containers.")
    parser.add_argument("--benchmark", type=Path,
                        help="Benchmark executable path inside the SDK mount.")
    parser.add_argument("--gpu", default=GPU, help="GPU index or UUID (default: 0).")
    parser.add_argument("--power-limit", type=int,
                        help="Explicit GPU power limit in watts; otherwise leave unchanged.")
    parser.add_argument(
        "--mps-config",
        type=Path,
        help=(
            "Runner-level YAML selecting the outer static or dynamic MPS "
            "policy and per-client resource settings. Explicit MPS command-line "
            "options override values loaded from this file."
        ),
    )
    parser.add_argument(
        "--mode",
        choices=("all", *MODES),
        default="all",
        help="Run static baseline first and Green Context second by default.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help=(
            "Run artifact root. Defaults to DUAL_RUNS_DIR, runs for static "
            "MPS, or a cap- and priority-specific runs_dynamic_* root for "
            "dynamic MPS."
        ),
    )
    parser.add_argument(
        "--skip-prepare",
        action="store_true",
        help="Reuse the existing cell-count-specific vectors YAML and command file.",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help=(
            "Generate role-local vectors and command files, then exit before "
            "changing GPU settings or starting MPS."
        ),
    )
    parser.add_argument(
        "--prepare-slots",
        type=int,
        help="Number of slots to generate during preparation (default: 10).",
    )
    parser.add_argument(
        "--run-slots",
        type=int,
        help=(
            "Execute this many leading slots from each prepared vector; the "
            "value must be a multiple of slots_per_pattern."
        ),
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=3600,
        help="Per-role process timeout in seconds (default: 3600).",
    )
    parser.add_argument(
        "--cells",
        type=int,
        help="Override the fixed cell count in both role configurations.",
    )
    parser.add_argument(
        "--frequency",
        type=int,
        help="Override the GPU graphics clock in both role configurations.",
    )
    parser.add_argument(
        "--restore-gpu-clocks",
        help=(
            "Known pre-run graphics-clock setting: MHz, MIN,MAX, or reset for "
            "an unlocked GPU. Required with --frequency when executing; "
            "the original lock range cannot be queried through nvidia-smi."
        ),
    )
    parser.add_argument(
        "--cuphy-target",
        help="Comma-separated PRACH,PDCCH,PUCCH,PDSCH,PUSCH Green Context SM counts.",
    )
    parser.add_argument(
        "--ldpc-algo",
        type=int,
        help="Override the cuPHY PUSCH LDPC decoder algorithm index.",
    )
    parser.add_argument(
        "--debug-mode",
        choices=("nsys",),
        help=(
            "Enable Nsight Systems profiling for the role selected by "
            "--nsys-profile-role."
        ),
    )
    parser.add_argument(
        "--enable-nvprof",
        action="store_true",
        help=(
            "Use cudaProfilerStart/Stop to restrict Nsight collection to timed "
            "pattern execution, excluding setup."
        ),
    )
    parser.add_argument(
        "--nsys-capture-range-count",
        type=int,
        default=10,
        help=(
            "Number of CUDA Profiler API ranges to collect when "
            "--enable-nvprof is set (default: 10)."
        ),
    )
    parser.add_argument(
        "--nsys-profile-role",
        choices=("both", "cuphy", "cumac"),
        default="both",
        help=(
            "Select which split-container workload is directly wrapped by "
            "Nsight Systems (default: both)."
        ),
    )
    parser.add_argument(
        "--nsys-secondary-nvtx-role",
        choices=("none", "cuphy", "cumac"),
        default="none",
        help=(
            "Optionally wrap the other split-container role in an NVTX-only "
            "Nsight Systems capture while --nsys-profile-role receives CUDA "
            "tracing (default: none)."
        ),
    )
    parser.add_argument(
        "--nsys-cuda-trace-scope",
        choices=("process-tree", "system-wide"),
        default="process-tree",
        help="CUDA trace discovery scope passed to Nsight Systems.",
    )
    parser.add_argument(
        "--nsys-bin",
        default="nsys",
        help="Nsight Systems CLI executable used for profiled workloads.",
    )
    parser.add_argument(
        "--nsys-gpu-metrics",
        action="store_true",
        help=(
            "Collect 20-kHz GB20x device metrics in the primary Nsight "
            "capture. Metrics are device-wide under concurrent MPS clients."
        ),
    )
    parser.add_argument(
        "--nsys-gpu-metrics-role",
        choices=("both", "cuphy", "cumac"),
        default="both",
        help=(
            "Select which directly profiled role collects device-wide GPU "
            "metrics (default: both). Use one role when both workloads are "
            "profiled concurrently."
        ),
    )
    parser.add_argument(
        "--nsys-gpu-metrics-set",
        default="gb20x",
        help="Nsight Systems GPU metric set (default: gb20x).",
    )
    parser.add_argument(
        "--nsys-cuda-event-trace",
        action="store_true",
        help=(
            "Trace CUDA event dependencies. Disabled by default because it "
            "can perturb cross-stream scheduling; CUDA graph node tracing "
            "remains enabled."
        ),
    )
    parser.add_argument(
        "--timeline-sync",
        action="store_true",
        help=(
            "Synchronize cuMAC to cuPHY slot boundaries with CUDA IPC events "
            "transported over a dedicated nvIPC channel."
        ),
    )
    parser.add_argument(
        "--timeline-debug-timestamps",
        action="store_true",
        help=(
            "Record and print per-slot GPU globaltimer timestamps immediately "
            "after cuPHY publishes and cuMAC consumes each boundary event."
        ),
    )
    parser.add_argument(
        "--cumac-start-delay-us",
        type=int,
        default=0,
        help=(
            "Delay cuMAC by this many microseconds after each imported cuPHY "
            "slot-boundary event (default: 0)."
        ),
    )
    parser.add_argument(
        "--power-iterations",
        type=int,
        help=(
            "Enable the C++ power loop with this iteration count; the testbench "
            "enforces a minimum of 100."
        ),
    )
    parser.add_argument(
        "--setup-once",
        action="store_true",
        help="Pass --O so all patterns reuse the first setup.",
    )
    parser.add_argument(
        "--execution",
        choices=EXECUTION_MODES,
        default="single-container",
        help=(
            "Launch both processes directly in the current container, or launch "
            "cuPHY/cuMAC through separate host-side docker exec calls."
        ),
    )
    parser.add_argument(
        "--cuphy-container",
        default=DEFAULT_CUPHY_CONTAINER,
        help="Container used for cuPHY in split-containers mode.",
    )
    parser.add_argument(
        "--cumac-container",
        default=DEFAULT_CUMAC_CONTAINER,
        help="Container used for cuMAC in split-containers mode.",
    )
    parser.add_argument(
        "--container-user",
        help=(
            "Optional Docker user or UID:GID for both split-container "
            "workloads; must resolve to the host UID. Defaults to each "
            "container's configured user, which must also match the host UID."
        ),
    )
    add_mps_arguments(parser, outer_mps_config)
    parser.add_argument(
        "--mps-container",
        help=(
            "Optionally start and control MPS inside this container; "
            "uses --container-user when provided."
        ),
    )
    args = parser.parse_args()
    CUBB = args.sdk_dir
    if not CUBB.is_absolute():
        parser.error("--sdk-dir must be an absolute path")
    BENCH = args.benchmark or (CUBB / "build.aarch64/testBenches/cubb_gpu_test_bench/cubb_gpu_test_bench")
    if not BENCH.is_absolute():
        BENCH = CUBB / BENCH
    GPU = args.gpu
    CUPHY_OUTER_SMS = outer_mps_config.get("static_sm_counts", DEFAULT_STATIC_SM_COUNTS)["cuphy"]
    GPU_POWER_W = str(args.power_limit) if args.power_limit is not None else None
    if args.power_limit is not None and args.power_limit <= 0:
        parser.error("--power-limit must be positive")
    if args.output_dir is not None:
        RUNS = args.output_dir.resolve()
    elif args.mps_policy == "dynamic" and "DUAL_RUNS_DIR" not in os.environ:
        RUNS = (
            ROOT
            / (
                "runs_dynamic_"
                f"cuphy{args.cuphy_mps_active_thread_percentage}_"
                f"priority{args.cuphy_mps_client_priority}_"
                f"cumac{args.cumac_mps_active_thread_percentage}_"
                f"priority{args.cumac_mps_client_priority}"
            )
        ).resolve()
    try:
        RUNS.relative_to(SDK_ROOT)
    except ValueError:
        parser.error(
            "the output directory must be inside the SDK root so both "
            "containers can access it"
        )
    if args.prepare_only and args.skip_prepare:
        parser.error("--prepare-only and --skip-prepare are mutually exclusive")
    if args.prepare_slots is not None and args.prepare_slots <= 0:
        parser.error("--prepare-slots must be positive")
    if args.run_slots is not None and args.run_slots <= 0:
        parser.error("--run-slots must be positive")
    if args.skip_prepare and args.prepare_slots is not None:
        parser.error("--prepare-slots cannot be used with --skip-prepare")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.cells is not None and args.cells <= 0:
        parser.error("--cells must be positive")
    if args.frequency is not None and args.frequency <= 0:
        parser.error("--frequency must be positive")
    if args.restore_gpu_clocks is not None:
        if args.frequency is None:
            parser.error("--restore-gpu-clocks requires --frequency")
        if args.restore_gpu_clocks != "reset":
            parts = args.restore_gpu_clocks.split(",")
            if (
                len(parts) not in (1, 2)
                or any(
                    re.fullmatch(r"[0-9]+", part) is None or int(part) <= 0
                    for part in parts
                )
                or (len(parts) == 2 and int(parts[0]) > int(parts[1]))
            ):
                parser.error("--restore-gpu-clocks must be positive MHz, MIN,MAX, or reset")
            args.restore_gpu_clocks = ",".join(str(int(part)) for part in parts)
    if args.frequency is not None and not args.prepare_only and args.restore_gpu_clocks is None:
        parser.error("--frequency requires --restore-gpu-clocks with the known pre-run setting")
    if args.ldpc_algo is not None and not 0 <= args.ldpc_algo <= 65535:
        parser.error("--ldpc-algo must be in the range 0..65535")
    if args.enable_nvprof and args.debug_mode != "nsys":
        parser.error("--enable-nvprof requires --debug-mode nsys")
    if args.nsys_gpu_metrics and args.debug_mode != "nsys":
        parser.error("--nsys-gpu-metrics requires --debug-mode nsys")
    if (
        args.nsys_gpu_metrics
        and args.nsys_profile_role != "both"
        and args.nsys_gpu_metrics_role not in ("both", args.nsys_profile_role)
    ):
        parser.error(
            "--nsys-gpu-metrics-role must select a directly profiled role"
        )
    if args.nsys_secondary_nvtx_role != "none" and args.debug_mode != "nsys":
        parser.error("--nsys-secondary-nvtx-role requires --debug-mode nsys")
    if (
        args.nsys_secondary_nvtx_role != "none"
        and (
            args.nsys_profile_role == "both"
            or args.nsys_secondary_nvtx_role == args.nsys_profile_role
        )
    ):
        parser.error(
            "--nsys-secondary-nvtx-role must name the role not selected by "
            "--nsys-profile-role"
        )
    if args.nsys_capture_range_count <= 0:
        parser.error("--nsys-capture-range-count must be positive")
    if args.timeline_debug_timestamps and not args.timeline_sync:
        parser.error("--timeline-debug-timestamps requires --timeline-sync")
    if args.cumac_start_delay_us < 0 or args.cumac_start_delay_us >= 500:
        parser.error("--cumac-start-delay-us must be in the range 0..499")
    if args.cumac_start_delay_us and not args.timeline_sync:
        parser.error("--cumac-start-delay-us requires --timeline-sync")
    if args.power_iterations is not None and args.power_iterations <= 0:
        parser.error("--power-iterations must be positive")
    validate_mps_arguments(parser, args)
    if args.execution == "split-containers":
        if not args.skip_prepare:
            parser.error(
                "--execution split-containers currently requires --skip-prepare"
            )
        if not args.timeline_sync:
            parser.error(
                "--execution split-containers requires --timeline-sync"
            )
    if (
        args.execution == "split-containers"
        and args.debug_mode == "nsys"
        and args.nsys_cuda_trace_scope == "system-wide"
        and args.nsys_profile_role == "both"
    ):
        parser.error(
            "system-wide split-container capture requires one direct profiler; "
            "select --nsys-profile-role cuphy or cumac"
        )
    cuphy_target = None
    if args.cuphy_target is not None:
        try:
            cuphy_target = [int(value) for value in args.cuphy_target.split(",")]
        except ValueError:
            parser.error("--cuphy-target must contain integers")
        if len(cuphy_target) != 5 or any(value <= 0 or value > CUPHY_OUTER_SMS for value in cuphy_target):
            parser.error(f"--cuphy-target requires five positive counts no greater than {CUPHY_OUTER_SMS}")
        prach, pdcch, pucch, _, _ = cuphy_target
        directional_ranges = ((64, prach), (16, pdcch), (48, pucch))
        if any(offset + count > CUPHY_OUTER_SMS for offset, count in directional_ranges):
            parser.error(f"--cuphy-target places a directional context outside {CUPHY_OUTER_SMS} SMs")
    modes = MODES if args.mode == "all" else (args.mode,)
    cells = args.cells if args.cells is not None else 17
    frequency = args.frequency
    prepare_slots = args.prepare_slots if args.prepare_slots is not None else 10

    if args.execution == "split-containers":
        for container in (args.cuphy_container, args.cumac_container):
            result = run(
                [
                    "docker",
                    "inspect",
                    "--format",
                    "{{.State.Running}} {{.HostConfig.IpcMode}} "
                    "{{.HostConfig.PidMode}}",
                    container,
                ]
            )
            namespace_state = result.stdout.split()
            if namespace_state[:2] != ["true", "host"]:
                raise SystemExit(
                    f"{container} must be running with host IPC"
                )
            if (
                args.debug_mode == "nsys"
                and args.nsys_cuda_trace_scope == "system-wide"
                and namespace_state[2:] != ["host"]
            ):
                raise SystemExit(
                    f"{container} must be running with host PID mode for "
                    "system-wide CUDA capture"
                )

    if not args.prepare_only:
        uid_containers = (
            [args.cuphy_container, args.cumac_container]
            if args.execution == "split-containers" else []
        )
        if args.mps_container is not None:
            uid_containers.append(args.mps_container)
        try:
            for container in dict.fromkeys(uid_containers):
                validate_container_uid(container, args.container_user)
        except ValueError as error:
            parser.error(str(error))

    commands: dict[tuple[str, str], list[str]] = {}
    for mode in modes:
        for role in ("cuphy", "cumac"):
            work = role_dir(mode, role)
            if args.skip_prepare:
                commands[(mode, role)] = shlex.split(
                    (work / "command.txt").read_text()
                )
            else:
                effective_config = materialize_config(
                    mode,
                    role,
                    prepare_slots,
                    cells,
                    frequency,
                    cuphy_target,
                    args.ldpc_algo,
                    args.debug_mode,
                )
                commands[(mode, role)] = prepare_vectors(
                    mode,
                    role,
                    prepare_slots,
                    cells,
                    effective_config,
                )
            if args.run_slots is not None:
                commands[(mode, role)] = select_run_slots(
                    mode,
                    role,
                    commands[(mode, role)],
                    args.run_slots,
                )

    cells_by_mode: dict[str, int] = {}
    try:
        for mode in modes:
            role_cells = {
                role: command_cell_count(mode, role, commands[(mode, role)])
                for role in ("cuphy", "cumac")
            }
            if len(set(role_cells.values())) != 1:
                parser.error(f"{mode}: cuPHY/cuMAC selected vector cell counts differ: {role_cells}")
            actual_cells = role_cells["cuphy"]
            if args.cells is not None and args.cells != actual_cells:
                parser.error(
                    f"--cells {args.cells} conflicts with the selected {mode} vectors "
                    f"({actual_cells} cells); prepare fresh inputs to change the workload"
                )
            cells_by_mode[mode] = actual_cells
    except ValueError as error:
        parser.error(str(error))

    ldpc_algorithms_by_mode: dict[str, int | None] = {}
    try:
        for mode in modes:
            if args.skip_prepare and mode == "green" and cuphy_target is not None:
                validate_prepared_target(mode, commands[(mode, "cuphy")], cuphy_target)
            actual_algorithm = command_ldpc_algorithm(mode, commands[(mode, "cuphy")])
            if args.skip_prepare and args.ldpc_algo is not None and args.ldpc_algo != actual_algorithm:
                parser.error(
                    f"--ldpc-algo {args.ldpc_algo} does not match the prepared {mode} "
                    f"vector's decoder override ({actual_algorithm}); prepare fresh inputs "
                    "without --skip-prepare to change the decoder"
                )
            ldpc_algorithms_by_mode[mode] = actual_algorithm
    except ValueError as error:
        parser.error(str(error))

    run_slots_by_mode: dict[str, int] = {}
    for mode in modes:
        role_counts = {
            role: command_slot_count(mode, role, commands[(mode, role)])
            for role in ("cuphy", "cumac")
        }
        if len(set(role_counts.values())) != 1:
            raise RuntimeError(
                f"{mode}: cuPHY/cuMAC slot counts differ: {role_counts}"
            )
        run_slots_by_mode[mode] = role_counts["cuphy"]

    if args.prepare_only:
        print(f"Prepared dual-process inputs under {RUNS}")
        return 0

    # --skip-prepare reuses the recorded executable, including a custom build
    # path. Validate what will actually run rather than the CLI's default.
    for mode in modes:
        for role in ("cuphy", "cumac"):
            command = commands[(mode, role)]
            if not command:
                raise RuntimeError(f"{mode}/{role}: prepared command is empty")
            benchmark = Path(command[0])
            if args.execution == "split-containers":
                container = args.cuphy_container if role == "cuphy" else args.cumac_container
                run(["docker", "exec",
                     *(["--user", args.container_user] if args.container_user else []),
                     container, "test", "-x", str(benchmark)])
            else:
                local_benchmark = benchmark if benchmark.is_absolute() else role_dir(mode, role) / benchmark
                if not local_benchmark.is_file() or not os.access(local_benchmark, os.X_OK):
                    raise SystemExit(f"Missing executable C++ testbench: {local_benchmark}")

    gpu_settings = GpuSettings(
        restore_gpu_clocks=args.restore_gpu_clocks,
        container=(
            args.cuphy_container
            if args.execution == "split-containers"
            else None
        )
    )
    mps = MpsController(
        policy=args.mps_policy,
        active_thread_percentages={
            "cuphy": args.cuphy_mps_active_thread_percentage,
            "cumac": args.cumac_mps_active_thread_percentage,
        },
        client_priorities={
            "cuphy": args.cuphy_mps_client_priority,
            "cumac": args.cumac_mps_client_priority,
        },
        static_partition_chunks=outer_mps_config.get(
            "static_partition_chunks", DEFAULT_STATIC_PARTITION_CHUNKS
        ),
        static_sm_counts=outer_mps_config.get(
            "static_sm_counts", DEFAULT_STATIC_SM_COUNTS
        ),
        source_config=args.mps_config,
        shared_filesystem=args.execution == "split-containers",
        container=args.mps_container,
        container_user=args.container_user,
        metadata_path=RUNS / "partition_metadata.json",
    )
    failures: dict[str, dict[str, int]] = {}
    try:
        gpu_settings.apply(args.frequency)
        mps.start()
        for mode in modes:
            results = launch_pair(
                mode,
                mps,
                commands,
                None if args.skip_prepare else prepare_slots,
                args.timeout,
                cells_by_mode[mode],
                frequency,
                cuphy_target if mode == "green" else None,
                ldpc_algorithms_by_mode[mode],
                args.debug_mode,
                args.enable_nvprof,
                args.nsys_capture_range_count,
                args.timeline_sync,
                args.timeline_debug_timestamps,
                args.cumac_start_delay_us,
                args.power_iterations,
                args.setup_once,
                args.execution,
                args.cuphy_container,
                args.cumac_container,
                run_slots_by_mode[mode],
                args.container_user,
                args.nsys_profile_role,
                args.nsys_secondary_nvtx_role,
                args.nsys_cuda_trace_scope,
                args.nsys_bin,
                args.nsys_gpu_metrics,
                args.nsys_gpu_metrics_role,
                args.nsys_gpu_metrics_set,
                args.nsys_cuda_event_trace,
            )
            failed = {role: rc for role, rc in results.items() if rc != 0}
            if failed:
                failures[mode] = failed
                print(f"WARNING: {mode} run failed: {failed}", file=sys.stderr)
    finally:
        try:
            mps.stop()
        finally:
            gpu_settings.restore()
    if failures:
        print(json.dumps({"failed_modes": failures}, indent=2), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "--_worker":
        run_owned_process(Path(sys.argv[2]), sys.argv[3], sys.argv[4:])
    elif len(sys.argv) == 5 and sys.argv[1] == "--_signal":
        signal_owned_process(Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]))
    else:
        def interrupted(signum: int, _frame: object) -> None:
            raise KeyboardInterrupt(f"received signal {signum}")

        signal.signal(signal.SIGTERM, interrupted)
        raise SystemExit(main())
