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

"""Require bitwise-identical stochastic state and CIR coefficients."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import h5py
import numpy as np


RANDOM_DATASET_PREFIXES = ("thetaRandLink", "phiRandLink", "rayCouplingRandLink")


def _bitwise_equal(reference: np.ndarray, repeated: np.ndarray) -> bool:
    """Compare arrays byte-for-byte, including signed zero and NaN payloads."""
    return (
        reference.shape == repeated.shape
        and reference.dtype == repeated.dtype
        and reference.tobytes() == repeated.tobytes()
    )


def _complex_values(dataset: h5py.Dataset) -> np.ndarray:
    values = np.asarray(dataset)
    return values["re"].astype(np.float64) + 1j * values["im"].astype(np.float64)


def verify_repeatability(reference_path: Path, repeated_path: Path) -> bool:
    """Check bitwise repeatability between two channel dumps.

    Args:
        reference_path: Path to the reference H5 dump.
        repeated_path: Path to the repeated-run H5 dump.

    Returns:
        True when the random state and CIR coefficients are bitwise identical;
        otherwise, False.

    Raises:
        OSError: If either H5 file cannot be opened.
        ValueError: If required datasets are missing, malformed, or inconsistent.

    Examples:
        passed = verify_repeatability(Path("reference.h5"), Path("repeated.h5"))
    """
    with h5py.File(reference_path, "r") as reference, h5py.File(repeated_path, "r") as repeated:
        reference_random_datasets = sorted(
            name for name in reference
            if name.startswith(RANDOM_DATASET_PREFIXES)
        )
        repeated_random_datasets = sorted(
            name for name in repeated
            if name.startswith(RANDOM_DATASET_PREFIXES)
        )
        if not reference_random_datasets:
            raise ValueError("No TDL/CDL random-state datasets found")
        if reference_random_datasets != repeated_random_datasets:
            missing = sorted(set(reference_random_datasets) - set(repeated_random_datasets))
            extra = sorted(set(repeated_random_datasets) - set(reference_random_datasets))
            raise ValueError(
                f"Random-state dataset set mismatch: missing={missing}, extra={extra}"
            )
        for name in reference_random_datasets:
            if not _bitwise_equal(reference[name][...], repeated[name][...]):
                print(f"FAIL: random-state dataset differs: {name}")
                return False

        if "timeChan" not in reference or "timeChan" not in repeated:
            raise ValueError("Both H5 files must contain timeChan")
        reference_cir_raw = reference["timeChan"][...]
        repeated_cir_raw = repeated["timeChan"][...]
        if _bitwise_equal(reference_cir_raw, repeated_cir_raw):
            print(
                f"PASS: {len(reference_random_datasets)} random-state datasets and "
                f"{reference_cir_raw.size} CIR coefficients are bitwise identical"
            )
            return True
        reference_cir = _complex_values(reference["timeChan"])
        repeated_cir = _complex_values(repeated["timeChan"])

        if reference_cir.shape != repeated_cir.shape:
            print(
                f"FAIL: timeChan shape differs: {reference_cir.shape} != {repeated_cir.shape}"
            )
            return False
        difference = np.abs(reference_cir - repeated_cir)
        print(
            f"FAIL: {np.count_nonzero(reference_cir != repeated_cir)}/"
            f"{reference_cir.size} CIR coefficients differ; "
            f"max absolute difference={np.max(difference):.9g}"
        )
        return False


def main() -> int:
    """Run the repeatability command-line interface.

    Args:
        None.

    Returns:
        Zero for a bitwise match, one for a mismatch, or two for an input or
        H5-read error.

    Raises:
        SystemExit: If command-line argument parsing fails.

    Examples:
        Run ``python verify_repeatability.py reference.h5 repeated.h5``.
    """
    parser = argparse.ArgumentParser(
        description="Check exact TDL/CDL repeatability for equal-seed H5 runs."
    )
    parser.add_argument("reference_h5", type=Path)
    parser.add_argument("repeated_h5", type=Path)
    args = parser.parse_args()

    for path in (args.reference_h5, args.repeated_h5):
        if not path.is_file():
            parser.error(f"H5 file not found: {path}")
    try:
        return 0 if verify_repeatability(args.reference_h5, args.repeated_h5) else 1
    except (KeyError, OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
