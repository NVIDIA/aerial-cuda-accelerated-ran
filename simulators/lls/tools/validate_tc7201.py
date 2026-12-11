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

"""Validate TC7201 using only aerial_lls-owned fixtures and native execution."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch

from aerial_lls.artifacts import (
    write_pusch_fapi_core,
    write_pusch_gnb_core,
    write_pusch_ue_cuphy,
)
from aerial_lls.compliance import close_shared_matlab_session
from aerial_lls.compliance.pusch import check_pusch
from aerial_lls.pusch import PuschCaseConfig, PuschCasePlan, first_trace_divergence
from aerial_lls.runtime import ExecutionPolicy

ROOT = Path(__file__).resolve().parents[1]
UE_ARTIFACT_SHA256 = "be9ac61e719bde74d37d8d059400689fbad1f78e11787628716403a529b8aa32"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_commit(repository: Path) -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _compare_h5_inventory(
    candidate: Path,
    inventory: dict[str, Any],
) -> dict[str, Any]:
    record = next(
        artifact
        for artifact in inventory["artifacts"]
        if str(artifact["path"]).endswith(candidate.name)
    )
    expected = {dataset["name"]: dataset for dataset in record["datasets"]}
    datasets: list[dict[str, Any]] = []
    with h5py.File(candidate, "r") as handle:
        names: list[str] = []
        handle.visititems(
            lambda name, item: (
                names.append(name) if isinstance(item, h5py.Dataset) else None
            )
        )
        for name in sorted(set(names) | set(expected)):
            if name not in handle or name not in expected:
                datasets.append({"name": name, "passed": False})
                continue
            value = handle[name][()]
            reference = expected[name]
            actual_hash = hashlib.sha256(np.asarray(value).tobytes()).hexdigest()
            datasets.append(
                {
                    "name": name,
                    "passed": (
                        list(value.shape) == reference["shape"]
                        and str(value.dtype) == reference["dtype"]
                        and actual_hash == reference["sha256"]
                    ),
                    "sha256": actual_hash,
                }
            )
    return {
        "passed": bool(datasets) and all(value["passed"] for value in datasets),
        "candidate": str(candidate),
        "datasets": datasets,
    }


def _write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# TC7201 aerial_lls fidelity validation",
        "",
        f"- Overall: **{'PASS' if report['passed'] else 'FAIL'}**",
        f"- Immutable semantic trace: **{'PASS' if report['semantic_trace']['passed'] else 'FAIL'}**",
        f"- UE cuPHY artifact: **{'PASS' if report['ue_artifact']['passed'] else 'FAIL'}**",
        f"- gNB cuPHY artifact: **{'PASS' if report['gnb_artifact']['passed'] else 'FAIL'}**",
        f"- gNB FAPI artifact: **{'PASS' if report['fapi_artifact']['passed'] else 'FAIL'}**",
        f"- MATLAB R2026a compliance: **{'PASS' if report['matlab_compliance']['passed'] else 'FAIL'}**",
        "",
        "The reference tensors and artifact dataset digests are immutable,",
        "aerial_lls-owned fixtures. No external reference-model checkout is required.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lls-root", type=Path, default=ROOT)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--report-json", type=Path, required=True)
    parser.add_argument("--report-md", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    fixture_root = args.lls_root / "tests/fixtures/tc7201"
    manifest = json.loads(
        (
            args.lls_root
            / "tests/fixtures/case_manifests/tc7201_semantic_manifest.json"
        ).read_text(encoding="utf-8")
    )
    config = PuschCaseConfig.from_semantic_manifest(manifest)
    trace_path = fixture_root / "tc7201_lls_tx_trace.npz"
    with np.load(trace_path, allow_pickle=False) as values:
        oracle = {name: values[name].copy() for name in values.files}

    target = torch.device(args.device)
    result = PuschCasePlan(
        config,
        ExecutionPolicy(
            device=str(target),
            fidelity="exact",
            precision="fp64",
            noise_backend="threefry",
        ),
    ).run(None)
    divergence = first_trace_divergence(result.transmit.trace, oracle)

    output = args.output_root / "GPU_test_input"
    output.mkdir(parents=True, exist_ok=True)
    ue_path = write_pusch_ue_cuphy(
        destination=output / "TVnr_7201_PUSCH_UE_CUPHY_s0p0.h5",
        config=config,
        payload=result.payload,
        result=result.transmit,
    )
    gnb_path = write_pusch_gnb_core(
        output / "TVnr_7201_PUSCH_gNB_CUPHY_s0p0.h5", config, result
    )
    fapi_path = write_pusch_fapi_core(
        output / "TVnr_7201_gNB_FAPI_s0.h5", config, result
    )
    inventory = json.loads(
        (fixture_root / "tc7201_oracle_h5_inventory.json").read_text(encoding="utf-8")
    )
    ue_comparison = {
        "passed": _sha256(ue_path) == UE_ARTIFACT_SHA256,
        "candidate": str(ue_path),
        "candidate_sha256": _sha256(ue_path),
        "expected_sha256": UE_ARTIFACT_SHA256,
    }
    gnb_comparison = _compare_h5_inventory(gnb_path, inventory)
    fapi_comparison = _compare_h5_inventory(fapi_path, inventory)
    try:
        compliance = asdict(check_pusch(config, result))
    finally:
        close_shared_matlab_session()

    report: dict[str, Any] = {
        "schema": "lls.tc7201_fidelity_closure.v3",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "tested_commit": _git_commit(args.lls_root.resolve().parents[1]),
        "case_identity": "pusch:7201",
        "source_revision": config.source_revision,
        "environment": {
            "device": str(target),
            "device_name": (
                torch.cuda.get_device_name(target) if target.type == "cuda" else "CPU"
            ),
            "precision": "fp64",
            "fidelity": "exact",
            "noise_backend": "threefry",
        },
        "semantic_trace": {
            "passed": divergence is None,
            "first_divergence": None if divergence is None else asdict(divergence),
            "oracle_sha256": _sha256(trace_path),
        },
        "ue_artifact": ue_comparison,
        "gnb_artifact": gnb_comparison,
        "fapi_artifact": fapi_comparison,
        "matlab_compliance": compliance,
        "reference_ownership": "aerial_lls immutable fixtures",
    }
    report["passed"] = bool(
        report["semantic_trace"]["passed"]
        and ue_comparison["passed"]
        and gnb_comparison["passed"]
        and fapi_comparison["passed"]
        and compliance["passed"]
    )
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_md.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _write_markdown(args.report_md, report)
    print(json.dumps({"passed": report["passed"], "report": str(args.report_json)}))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
