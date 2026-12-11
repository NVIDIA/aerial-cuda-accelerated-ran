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

"""Generate a catalog BFW variant using the optional PyTorch reference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from aerial_lls.regression.ml_tv_generators import gen_ml_tv_bfw

from .adapter import EstimatorModel
from .estimator import ADAPTIVE_RZF


def _rzf_lambda(value: str) -> float | str:
    return value if value == ADAPTIVE_RZF else float(value)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case_id", type=int)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dependency-tv-dir", type=Path)
    parser.add_argument(
        "--input-snr-scale",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="rescale each UE's channel to its target SNR, as the runtime does "
        "with ACAR_ML_BFW_INPUT_SNR_SCALE=ON (default)",
    )
    parser.add_argument(
        "--rzf-lambda-c",
        type=_rzf_lambda,
        help="initial rZF factor c (lam = c * K), or 'adaptive' for the v3.6.2 "
        "form, matching ACAR_ML_BFW_RZF_LAMBDA_C; default: the bundle's value",
    )
    args = parser.parse_args(argv)
    output_dir = args.output_dir.expanduser().resolve()
    model = EstimatorModel(
        device=args.device,
        input_snr_scale=args.input_snr_scale,
        rzf_lambda_c=args.rzf_lambda_c,
    )
    artifacts = gen_ml_tv_bfw(
        args.case_id,
        output_dir=output_dir,
        device=args.device,
        beamformer=model.estimate,
        dependency_tv_dir=args.dependency_tv_dir,
    )
    sidecar = output_dir / "generation.json"
    metadata = json.loads(sidecar.read_text())
    manifest = model.estimator.bundle.manifest
    metadata["model"] = {
        "name": manifest["name"],
        "version": manifest["version"],
        "weights_sha256": manifest["sha256"]["weights"],
        "source_sha256": manifest["source_sha256"],
        **model.input_settings,
    }
    temporary = sidecar.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(metadata, indent=2) + "\n")
    temporary.replace(sidecar)
    for path in artifacts.paths:
        print(path)


if __name__ == "__main__":
    main()
