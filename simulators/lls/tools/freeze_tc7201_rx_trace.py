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

"""Freeze selected TC7201 receive boundaries from accepted HDF5 artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

DATASETS = (
    "DataRx",
    "X_tf",
    "X_tf_fp16",
    "reference_ChEst_w_delay_est_H_LS_est_save0",
    "reference_H_est0",
    "reference_nCov0",
    "reference_Eq_coef0",
    "reference_X_est0",
    "reference_eqOutLLRs0",
    "reference_LLR_descr",
    "reference_derateCbsIndices",
    "reference_derateCbsIndicesSizes",
    "reference_derateCbs",
    "reference_rmOutLLRs0",
    "reference_TbCbs_est0",
    "reference_ldpcNumItr",
    "tb_data",
    "tb_payload",
    "tbErr",
    "cbErr0",
    "reference_noiseVardB",
    "reference_postEqNoiseVardB",
    "reference_rsrpdB",
    "reference_rssi0",
    "reference_sinrdB",
    "reference_postEqSinrdB",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _portable(value: np.ndarray) -> np.ndarray:
    if value.dtype.names == ("re", "im"):
        component = np.float16 if value.dtype["re"].itemsize == 2 else np.float32
        return (
            value["re"].astype(component).astype(np.float32)
            + 1j * value["im"].astype(component).astype(np.float32)
        ).astype(np.complex64)
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuphy", type=Path, required=True)
    parser.add_argument("--fapi", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source-label", default="accepted TC7201 reference TVs")
    args = parser.parse_args()

    frozen: dict[str, np.ndarray] = {}
    inventory: dict[str, object] = {}
    with h5py.File(args.cuphy, "r") as handle:
        for name in DATASETS:
            value = _portable(handle[name][()])
            frozen[name] = value
            inventory[name] = {"shape": list(value.shape), "dtype": str(value.dtype)}
    with h5py.File(args.fapi, "r") as handle:
        for name in ("IND1", "IND1_CbCrcStatus", "PDU1_payload"):
            value = handle[name][()]
            frozen[f"fapi_{name}"] = value
            inventory[f"fapi_{name}"] = {
                "shape": list(value.shape),
                "dtype": str(value.dtype),
            }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **frozen)
    metadata = {
        "schema": "lls.tc7201.rx_trace.v2",
        "case_id": 7201,
        "source": args.source_label,
        "cuphy_sha256": _sha256(args.cuphy),
        "fapi_sha256": _sha256(args.fapi),
        "trace_sha256": _sha256(args.output),
        "datasets": inventory,
    }
    args.manifest.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
