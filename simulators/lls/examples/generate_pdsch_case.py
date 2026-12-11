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

"""Generate one typed PDSCH case or invoke the compliance boundary."""

from __future__ import annotations

import argparse
from pathlib import Path

from _runtime import add_runtime_arguments, policy_from_args

from aerial_lls.pdsch.catalogs.gentv import pdsch_gentv_case


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate or compliance-check one aerial_lls PDSCH case."
    )
    parser.add_argument("case", type=int, nargs="?", default=3201)
    parser.add_argument(
        "--mode",
        choices=("genTV", "testCompliance", "both"),
        default="genTV",
    )
    parser.add_argument(
        "--compliance-backend", choices=("none", "matlab"), default="none"
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-root", type=Path)
    add_runtime_arguments(parser, workload="gentv")
    args = parser.parse_args(argv)

    if args.mode != "genTV" and args.execution_mode != "auto":
        parser.error(
            "--execution-mode is supported only by the typed GenTV path; "
            "compliance owns its execution lifecycle"
        )

    output_root = args.output_root or Path(f"/tmp/aerial_lls/pdsch_{args.case}")
    if args.mode == "genTV":
        case = pdsch_gentv_case(args.case)
        execution = case.run(
            output_root=output_root,
            policy=policy_from_args(args),
        )
        artifacts = case.emit_tv(execution)
        print(f"TC{args.case}: passed={execution.passed} detected={execution.detected}")
        for path in artifacts.paths:
            print(path)
        return int(not execution.passed)

    # Compliance owns a MATLAB/fixture lifecycle beyond the numerical catalog.
    from aerial_lls.regression.applications.gentv.testCompGenTV_pdsch import (
        testCompGenTV_pdsch,
    )

    total, failed, compliance_total, compliance_failed = testCompGenTV_pdsch(
        args.case,
        args.mode,
        complianceBackend=args.compliance_backend,
        _device=args.device,
        _fidelity=args.execution,
        _precision=args.precision,
        _noise_backend=args.noise_backend,
        _torch_threads=args.torch_threads,
        _output_root=output_root,
    )
    print(
        f"TC{args.case}: total={total} failed={failed} "
        f"compliance_total={compliance_total} "
        f"compliance_failed={compliance_failed}"
    )
    return int(bool(failed or compliance_failed))


if __name__ == "__main__":
    raise SystemExit(main())
