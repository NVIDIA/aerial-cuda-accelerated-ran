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

"""Prove accepted SRS products can replace the serialization-time replay."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from aerial_lls.ulmix import executable_ulmix_tv_case_ids, resolve_ulmix_case

from aerial_lls.artifacts.srs import write_srs_fapi, write_srs_gnb_cuphy
from aerial_lls.runtime import ExecutionPolicy
from aerial_lls.srs import gentv_case_ids
from aerial_lls.srs.catalogs.gentv import srs_gentv_case
from aerial_lls.srs.cuphy_receiver import detect_srs_cuphy_reference
from aerial_lls.srs.receiver_tables import derive_srs_receiver_tables
from aerial_lls.validation.h5_compare import compare_h5_exact


def _chunks(values: tuple[int, ...], workers: int) -> tuple[tuple[int, ...], ...]:
    return tuple(values[index::workers] for index in range(workers))


def _compare_files(left: tuple[Path, ...], right: tuple[Path, ...]) -> tuple[str, ...]:
    left_by_name = {path.name: path for path in left}
    right_by_name = {path.name: path for path in right}
    if set(left_by_name) != set(right_by_name):
        missing = sorted(set(left_by_name) ^ set(right_by_name))
        return tuple(f"missing:{name}" for name in missing)
    mismatches: list[str] = []
    for name in sorted(left_by_name):
        comparison = compare_h5_exact(left_by_name[name], right_by_name[name])
        mismatches.extend(
            f"{name}:{dataset['name']}"
            for dataset in comparison["datasets"]
            if not dataset["passed"]
        )
    return tuple(mismatches)


def _validate_srs_chunk(
    device: str, cases: tuple[int, ...]
) -> tuple[tuple[int, tuple[str, ...]], ...]:
    policy = ExecutionPolicy(
        device=device,
        fidelity="exact",
        precision="fp64",
        noise_backend="threefry",
    )
    failures: list[tuple[int, tuple[str, ...]]] = []
    tables = derive_srs_receiver_tables()
    for case_id in cases:
        execution = srs_gentv_case(case_id).run(policy=policy)
        result = execution.accepted
        reference = detect_srs_cuphy_reference(
            result.detector_input.detach().cpu().numpy(), result.config, tables
        )
        with TemporaryDirectory(prefix=f"aerial_lls-srs-reuse-{case_id}-") as root:
            output = Path(root)
            accepted_paths = (
                write_srs_gnb_cuphy(output / "accepted_gnb.h5", result),
                write_srs_fapi(output / "accepted_fapi.h5", result),
            )
            reference_paths = (
                write_srs_gnb_cuphy(output / "reference_gnb.h5", result, reference),
                write_srs_fapi(output / "reference_fapi.h5", result, reference),
            )
            mismatches_list: list[str] = []
            for accepted, reference_path in zip(
                accepted_paths, reference_paths, strict=True
            ):
                comparison = compare_h5_exact(accepted, reference_path)
                mismatches_list.extend(
                    f"{accepted.name}:{dataset['name']}"
                    for dataset in comparison["datasets"]
                    if not dataset["passed"]
                )
            mismatches = tuple(mismatches_list)
        if mismatches:
            failures.append((case_id, mismatches))
    return tuple(failures)


def _validate_ulmix_chunk(
    device: str, cases: tuple[int, ...]
) -> tuple[tuple[int, tuple[str, ...]], ...]:
    from aerial_lls.ulmix.execution import run_ulmix_tvs

    from aerial_lls.artifacts.ulmix import write_ulmix_artifacts

    failures: list[tuple[int, tuple[str, ...]]] = []

    def compare_writer(_root: Path, result: object) -> tuple[Path, ...]:
        case_id = int(result.case_id)  # type: ignore[attr-defined]
        with TemporaryDirectory(
            prefix=f"aerial_lls-ulmix-srs-reuse-{case_id}-"
        ) as root:
            output = Path(root)
            accepted = write_ulmix_artifacts(
                output / "accepted",
                replace(
                    result,
                    reuse_srs_receiver_outputs_for_artifacts=True,
                ),
            )
            reference = write_ulmix_artifacts(
                output / "reference",
                replace(
                    result,
                    reuse_srs_receiver_outputs_for_artifacts=False,
                ),
            )
            mismatches = _compare_files(accepted, reference)
        if mismatches:
            failures.append((case_id, mismatches))
        return ()

    with TemporaryDirectory(prefix="aerial_lls-ulmix-reuse-run-") as root:
        run_ulmix_tvs(
            cases,
            root,
            artifact_writer=compare_writer,
            device=device,
            fidelity="exact",
            precision="fp64",
            noise_backend="threefry",
        )
    return tuple(failures)


def _run_parallel(
    worker: object,
    cases: tuple[int, ...],
    devices: tuple[str, ...],
) -> tuple[tuple[int, tuple[str, ...]], ...]:
    chunks = _chunks(cases, len(devices))
    with ProcessPoolExecutor(max_workers=len(devices)) as pool:
        futures = [
            pool.submit(worker, device, chunk)
            for device, chunk in zip(devices, chunks, strict=True)
            if chunk
        ]
        return tuple(failure for future in futures for failure in future.result())


def _ulmix_cases() -> tuple[int, ...]:
    """Return direct SRS-bearing TVs plus hidden BFW ULMIX dependencies."""

    from aerial_lls.bfw import gentv_case_ids as bfw_case_ids
    from aerial_lls.bfw import resolve_gentv_case as resolve_bfw_case
    from aerial_lls.bfw.dependencies import dependency_tv_ids

    direct = tuple(
        case_id
        for case_id in executable_ulmix_tv_case_ids()
        if resolve_ulmix_case(case_id).row.srs_configs
    )
    dependencies = tuple(
        tv_id
        for case_id in bfw_case_ids()
        for tv_id in dependency_tv_ids(resolve_bfw_case(case_id))
        if not 8000 <= tv_id < 9000
    )
    return tuple(dict.fromkeys((*direct, *dependencies)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=("srs", "ulmix", "all"), default="all")
    parser.add_argument(
        "--devices", nargs="+", default=("cuda:0", "cuda:1", "cuda:2", "cuda:3")
    )
    parser.add_argument("--cases", nargs="+", type=int)
    args = parser.parse_args()
    devices = tuple(args.devices)
    failures: list[tuple[str, int, tuple[str, ...]]] = []
    if args.scope in {"srs", "all"}:
        cases = tuple(args.cases) if args.cases is not None else gentv_case_ids()
        for case_id, mismatches in _run_parallel(_validate_srs_chunk, cases, devices):
            failures.append(("srs", case_id, mismatches))
        print(f"standalone SRS: {len(cases)} cases", flush=True)
    if args.scope in {"ulmix", "all"}:
        cases = tuple(args.cases) if args.cases is not None else _ulmix_cases()
        for case_id, mismatches in _run_parallel(_validate_ulmix_chunk, cases, devices):
            failures.append(("ulmix", case_id, mismatches))
        print(f"SRS-bearing ULMIX: {len(cases)} cases", flush=True)
    for scope, case_id, mismatches in failures:
        print(f"FAIL {scope} {case_id}: {', '.join(mismatches)}", flush=True)
    print(f"receiver-reuse mismatches: {len(failures)}", flush=True)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
