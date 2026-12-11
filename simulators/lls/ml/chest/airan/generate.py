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

"""Generate a catalog PUSCH variant with the ML channel estimator."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import h5py
import numpy as np

from aerial_lls.regression.ml_tv_generators import gen_ml_tv_pusch

from .adapter import EstimatorModel
from .bundle import ENGINES, QAT_SPEC


def _write_record(model: EstimatorModel, case_id: int, output_dir: Path) -> Path:
    """Write one entry per distinct (requested, used, reason, detail) estimator outcome."""
    outcomes = Counter(
        (record.requested, record.used, record.reason, record.detail)
        for record in model.records
    )
    manifest = model.bundle.manifest
    native = manifest.get("mr_reference", {})
    metadata = {
        "case": case_id,
        "bundle": model.bundle.name,
        "model": {
            "name": model.bundle.name,
            "version": manifest["version"],
            "upstream_commit": manifest["upstream"]["commit"],
            "contract_version": manifest["contract"]["version"],
            "files_sha256": {
                key: entry["sha256"] for key, entry in manifest["files"].items()
            },
            "source_sha256": manifest["source_sha256"],
            "native_commit": native.get("commit"),
            "native_params_sha256": native.get("params_bin_sha256"),
            "wrapper_padding": manifest["wrapper"]["padding"],
            "native_compatibility": manifest.get("native_compatibility"),
        },
        "requested_backend": model.backend,
        "strict": model.strict,
        "allow_mmse_fallback": model.allow_mmse_fallback,
        "estimators": [
            {
                "requested": requested,
                "used": used,
                "reason": reason,
                "detail": detail,
                "count": count,
            }
            for (requested, used, reason, detail), count in outcomes.items()
        ],
    }
    target = output_dir / "ml_chest_generation" / f"TC{case_id}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(metadata, indent=2) + "\n")
    return target


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case_id", type=int)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--backend",
        choices=ENGINES,
        default=QAT_SPEC,
        help="qat_spec: PyTorch QAT spec; mxkn: emulation of the CUDA chain "
        "(needs nvcc; falls back to qat_spec with a warning)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="fail instead of falling back to qat_spec when the backend cannot run",
    )
    parser.add_argument(
        "--allow-mmse-fallback",
        action="store_true",
        help="allow the configured built-in estimator when CUDA is unavailable",
    )
    args = parser.parse_args(argv)
    model = EstimatorModel(
        backend=args.backend,
        device=args.device,
        strict=args.strict,
        allow_mmse_fallback=args.allow_mmse_fallback,
    )
    artifacts = gen_ml_tv_pusch(
        args.case_id,
        output_dir=args.output_dir,
        device=args.device,
        channel_estimator=model.estimate,
    )
    # cuPHY's LS-injection test selects its SNR threshold from this backend.
    for path in artifacts.gnb_cuphy:
        with h5py.File(path, "a") as artifact:
            prefix = "reference_ChEst_w_delay_est_H_LS_est_save"
            for name in tuple(artifact):
                if name.startswith(prefix):
                    artifact.create_dataset(
                        "reference_ml_chest_H_LS_est" + name.removeprefix(prefix),
                        data=artifact[name][()],
                    )
            artifact.create_dataset(
                "ml_chest_backend", data=np.bytes_(model.used_backend)
            )
    record = _write_record(model, args.case_id, args.output_dir)
    print(
        f"PUSCH {args.case_id} ML channel estimation: {model.used_backend} ({record})"
    )
    for path in artifacts.paths:
        print(path)


if __name__ == "__main__":
    main()
