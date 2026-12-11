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

"""Run the real two-cell MLBF checker, including numerical and execution failures.

Only temporary TV copies are changed. This is an optional GPU regression (77
means required GPU, Python dependencies or reference TVs were not provisioned).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import resource
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from slot_pattern_test import gpu_present

SKIPPED = 77
ROWS = re.compile(
    r"MLBF_MI worker=\d+ slot=(\d+) cell=(\d+) group=(\d+) module=(\w+) "
    r"reference_dataset=(\w+) prgs=\d+ reference=\S+ cuda=\S+ "
    r"loss_percent=(\S+) result=(\w+)"
)


def replace_with_mismatched_reference(path: Path) -> None:
    """Use an independent ZF reference to deliberately fail the learned MI gate.

    TV9890's alpha-fairness model sacrifices some sum MI for fairness. For this
    fixed fixture, a normalized zero-forcing reference has about 32 bits/use,
    versus about 28 for its learned native output: a clear numerical failure.
    This fault fixture is never written back to the provisioned TV collection.
    """
    import h5py
    import numpy as np

    with h5py.File(path, "r+") as tv:
        layers = tv["cuphyBfwLayerPrm"][()].reshape(-1)[:16]
        group = tv["cuphyBfwUeGrpPrm"][()].reshape(-1)[0]
        if (int(group["nPrbGrp"]), int(group["nRxAnt"]), int(group["nBfLayers"])) != (
            137,
            64,
            16,
        ):
            raise AssertionError(
                "The numerical-failure fixture requires TV9890's 8x2 layout"
            )
        columns = []
        for layer in layers:
            index = int(layer["chEstInfoBufIdx"])
            # This fixture uses equal two-PRB SRS/BFW groups with zero origin.
            if int(tv["chEstBuf_startPrbGrps"][()].reshape(-1)[index]) != 0:
                raise AssertionError("Unexpected TV9890 channel-buffer origin")
            source = tv[f"chEstBufHalf{index}"][()]
            channel = source["re"].astype(float) + 1j * source["im"].astype(float)
            columns.append(channel[int(layer["ueLayerIndex"])].T)
        channel = np.stack(columns, axis=-1)
        receive = channel.transpose(0, 2, 1)
        conjugate = receive.conj().transpose(0, 2, 1)
        weights = conjugate @ np.linalg.inv(receive @ conjugate)
        weights /= np.linalg.norm(weights, axis=(1, 2), keepdims=True)
        output = tv["bfwMlUeGrp0"][()]
        output["re"] = weights.transpose(0, 2, 1).real
        output["im"] = weights.transpose(0, 2, 1).imag
        tv["bfwMlUeGrp0"][...] = output


def run_case(
    binary: Path,
    repo: Path,
    work: Path,
    anchor: Path,
    su: Path,
    mu: Path,
    mode: int,
    variant: str,
) -> None:
    # The first cell has two SU groups; the second cell has one MU group.
    # The latter's global group index is 2, but its reference suffix must be 0.
    active = {"PDSCH": [str(anchor), str(anchor)], "DLBFW": [str(su), str(mu)]}
    scenario = {
        "cells": 2,
        "slots_per_pattern": 10,
        "slots": [active, active, *({} for _ in range(8))],
        "green_context_sm_alloc": {"PDSCH": [0, 16]},
    }
    vectors = work / f"{variant}-{mode}.yaml"
    vectors.write_text(json.dumps(scenario, indent=2) + "\n")
    command = [
        str(binary),
        "-n",
        "-i",
        str(vectors),
        "-u",
        "5",
        "-r",
        "1",
        "-w",
        "0",
        "-m",
        str(mode),
        "-c",
        str(min(os.sched_getaffinity(0))),
        "--D",
        "--G",
        "--c",
        "DLBFW",
        "--F",
        str(repo / "cuPHY/config/ml_bfw_config.yaml"),
        "--setup-level",
        "2",
    ]
    result = subprocess.run(
        command,
        cwd=work,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=90,
    )
    (work / f"{variant}-{mode}.log").write_text(result.stdout)
    (work / f"{variant}-{mode}.status").write_text(f"{result.returncode}\n")
    rows = ROWS.findall(result.stdout)
    try:
        if variant == "missing":
            assert result.returncode != 0, (
                "Missing learned reference exited successfully"
            )
            assert "MLBF_MI ERROR:" in result.stdout, (
                "Expected native checker execution error"
            )
            assert "bfwMlUeGrp0" in result.stdout, (
                "Error did not identify the missing reference"
            )
        else:
            expected = {
                (slot, cell, group, module, dataset)
                for slot in ("0", "1")
                for cell, group, module, dataset in (
                    ("0", "0", "rZF", "bfwBuf0"),
                    ("0", "1", "rZF", "bfwBuf1"),
                    ("1", "0", "MLBF", "bfwMlUeGrp0"),
                )
            }
            assert {row[:5] for row in rows} == expected, (
                "Incomplete two-cell/group/slot coverage"
            )
            assert len(rows) == len(expected), "Duplicate native MI group evaluations"
            if variant == "baseline":
                assert result.returncode == 0, "Baseline benchmark failed"
                assert all(row[-1] == "PASS" for row in rows), "Baseline MI failed"
                assert "DLBFW MI reference check: PASSED!" in result.stdout
            else:
                assert result.returncode == 1, (
                    "Numerical MI failure did not produce exit 1"
                )
                assert "MLBF_MI ERROR:" not in result.stdout, (
                    "Expected numerical failure, not invalid input"
                )
                assert all(row[-1] == "FAIL" for row in rows if row[1] == "1"), (
                    "Expected MU MI to fail in both slots"
                )
                assert all(row[-1] == "PASS" for row in rows if row[1] == "0")
                assert "DLBFW MI reference check: FAILED!" in result.stdout
    except AssertionError:
        print("Command:", " ".join(command))
        print(result.stdout)
        raise
    print(f"PASS: native MLBF mode={mode} variant={variant} exit={result.returncode}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("repo_root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if os.environ.get("ENABLE_ML_BFW_MI") != "1":
        print("SKIP: set ENABLE_ML_BFW_MI=1 to run the GPU MI test")
        return SKIPPED
    repo = args.repo_root.resolve()
    vectors = Path(
        os.environ.get("ACAR_ML_BFW_MI_TEST_VECTORS", repo / "testVectors")
    ).resolve()
    mu = vectors / "TVnr_9890_BFW_gNB_CUPHY_s0.h5"
    su = vectors / "TVnr_9904_BFW_gNB_CUPHY_s0.h5"
    anchor = vectors / "TVnr_DLMIX_13067_PDSCH_gNB_CUPHY_s0p15.h5"
    for path in (mu, su, anchor):
        if not path.is_file() or path.stat().st_size <= 1024:
            print(f"ERROR: required TV payload is unavailable: {path}", file=sys.stderr)
            return 1
    if not gpu_present():
        print("SKIP: a CUDA GPU is required")
        return SKIPPED
    try:
        import h5py
        import numpy  # noqa: F401 -- required to create the numerical-failure fixture
    except ImportError:
        print("SKIP: h5py and NumPy are required")
        return SKIPPED
    with h5py.File(mu) as tv:
        if "bfwMlUeGrp0" not in tv:
            print("ERROR: TV9890 requires the PyTorch reference bfwMlUeGrp0", file=sys.stderr)
            return 1
    # Execution-error fixtures may terminate a worker; keep core dumps out of CI.
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with tempfile.TemporaryDirectory(prefix="cubb-mlbf-mi-") as directory:
        work = args.output_dir.resolve() if args.output_dir else Path(directory)
        work.mkdir(parents=True, exist_ok=True)
        for variant in ("baseline", "missing", "numerical"):
            copy = work / variant / mu.name
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(mu, copy)
            if variant == "missing":
                with h5py.File(copy, "r+") as tv:
                    del tv["bfwMlUeGrp0"]
            elif variant == "numerical":
                replace_with_mismatched_reference(copy)
            for mode in (0, 1):
                run_case(
                    args.binary.resolve(), repo, work, anchor, su, copy, mode, variant
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
