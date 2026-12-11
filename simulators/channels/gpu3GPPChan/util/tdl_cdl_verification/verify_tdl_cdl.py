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

"""Verify TDL and CDL H5 dumps with the matching NumPy reference model."""

import argparse
import glob
import sys
from pathlib import Path
from typing import Callable, List, Optional

import numpy as np
import h5py

from verify_cdl import verify_cdl
from verify_tdl import verify_tdl


Verifier = Callable[[str, int, Optional[int]], np.ndarray]


def verify_k_factor(path: Path, expected_k: Optional[float] = None) -> None:
    """Check the requested K and RMS spread using exported native powers/delays."""
    with h5py.File(path, "r") as data:
        if "kFactorDb" not in data:
            if expected_k is not None:
                raise ValueError("Custom K-factor case requires a kFactorDb dataset")
            return
        exported_k = float(np.asarray(data["kFactorDb"]).ravel()[0])
        if expected_k is not None:
            np.testing.assert_allclose(exported_k, float(np.float32(expected_k)), rtol=0, atol=1e-5,
                                       err_msg="Exported K-factor differs from the requested setting")
        tdl = "tdlCfg" in data
        cfg = data["tdlCfg" if tdl else "cdlCfg"][0]
        components = int(cfg["numPath" if tdl else "numRay"])
        powers = np.asarray(data["firNzPw"], dtype=float).ravel() ** 2
        powers[1:] *= components  # The specular component has only one ray.
        requested_k = exported_k if expected_k is None else float(np.float32(expected_k))
        actual_k = 10.0 * np.log10(powers[0] / powers[1:].sum())
        np.testing.assert_allclose(actual_k, requested_k, rtol=0, atol=1e-4)
        np.testing.assert_allclose(powers.sum(), 1.0, rtol=0, atol=1e-6)
        indices = np.asarray(data["firNzIdx"]).ravel()
        mapping = np.asarray(data["firNzTapMap"], dtype=int).ravel()
        delays = indices[mapping] * 1e9 / float(cfg["f_samp"])
        weights = powers / powers.sum()
        mean = np.dot(weights, delays)
        spread = np.sqrt(np.dot(weights, (delays - mean) ** 2))
        # Nearest-sample rounding can change weighted RMS by at most half a sample.
        tolerance_ns = 0.5e9 / float(cfg["f_samp"]) + 1e-4
        np.testing.assert_allclose(spread, float(cfg["delaySpread"]), rtol=0, atol=tolerance_ns)
        print(f"K-factor contract PASS: K={actual_k:.5f} dB, RMS={spread:.5f} ns")


def _expand_paths(patterns: List[str]) -> List[Path]:
    paths: List[Path] = []
    for pattern in patterns:
        matches = sorted(Path(path) for path in glob.glob(pattern))
        if matches:
            paths.extend(matches)
        else:
            paths.append(Path(pattern))
    return paths


def _select_verifier(path: Path) -> Verifier:
    if path.name.startswith("tdlChan_"):
        return verify_tdl
    if path.name.startswith("cdlChan_"):
        return verify_cdl
    raise ValueError(
        f"Cannot select a verifier for {path}; expected a tdlChan_*.h5 "
        "or cdlChan_*.h5 filename"
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify TDL/CDL H5 dumps from tdl_chan_ex and cdl_chan_ex."
    )
    parser.add_argument("h5_file", nargs="+", help="Path(s) or glob(s) for channel H5 files")
    parser.add_argument("--verbose", "-v", action="store_true", help="Print max error per link")
    parser.add_argument("--tti", type=int, default=None, help="TTI index (default: filename)")
    parser.add_argument("--expected-k-factor-db", type=float, default=None,
                        help="Independently requested K; require matching H5 metadata and powers")
    args = parser.parse_args()
    if args.expected_k_factor_db is not None and not np.isfinite(args.expected_k_factor_db):
        parser.error("--expected-k-factor-db must be finite")

    all_pass = True
    for path in _expand_paths(args.h5_file):
        if not path.is_file():
            print(f"File not found: {path}", file=sys.stderr)
            all_pass = False
            continue

        try:
            verifier = _select_verifier(path)
            result = verifier(str(path), int(args.verbose), args.tti)
            verify_k_factor(path, args.expected_k_factor_db)
            threshold = 0.002 if "FP32" in str(path) else 0.015
            if np.max(np.abs(result[:, 2:])) >= threshold:
                all_pass = False
        except Exception as error:
            print(f"Error verifying {path}: {error}", file=sys.stderr)
            all_pass = False

    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
