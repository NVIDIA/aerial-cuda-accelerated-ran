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

"""CRC metadata must establish eligibility for failed-decode exemptions."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from aerial_lls.validation.compare_h5 import CompareOptions, compare_h5_files


def _write_pair(root: Path, status: np.ndarray, form: str) -> tuple[Path, Path]:
    paths = root / "reference.h5", root / "candidate.h5"
    for index, path in enumerate(paths):
        with h5py.File(path, "w") as handle:
            if form == "fapi":
                pdu = np.empty(status.shape, dtype=[("tbErr", status.dtype)])
                pdu["tbErr"] = status
                handle["PDU0"] = pdu
                name = "PDU0_payload"
            elif form == "ue":
                handle["tb0_tbErr"] = status
                name = "tb0_payload"
            else:
                handle["tbErr"] = status
                name = "reference_TbCbs_est0" if form == "indexed" else "tb_payload"
            handle[name] = np.full(4, index, dtype=np.uint8)
    return paths


@pytest.mark.parametrize("form", ["fapi", "ue", "indexed", "aggregate"])
@pytest.mark.parametrize(
    "status",
    [
        np.array([], dtype=np.uint8),
        np.array([np.nan]),
        np.array([np.inf]),
        np.array([-np.inf]),
        np.array([-1]),
        np.array([2]),
        np.array([0.5]),
        np.array([1j]),
        np.array([b"failed"]),
    ],
)
def test_invalid_crc_cannot_exempt_payload(
    tmp_path: Path, status: np.ndarray, form: str
) -> None:
    paths = _write_pair(tmp_path, status, form)
    stats, issues = compare_h5_files(
        *paths, CompareOptions(allow_failed_decode_output_variance=True)
    )
    assert stats.failures > 0
    assert any("invalid CRC metadata" in issue.reason for issue in issues)
    assert stats.semantic == 0


@pytest.mark.parametrize("form", ["fapi", "ue", "indexed", "aggregate"])
@pytest.mark.parametrize("dtype", [np.bool_, np.uint32, np.float64])
@pytest.mark.parametrize("status", [0, 1])
def test_valid_crc_preserves_failed_only_allowance(
    tmp_path: Path, form: str, dtype: type, status: int
) -> None:
    paths = _write_pair(tmp_path, np.array([status], dtype=dtype), form)
    stats, issues = compare_h5_files(
        *paths, CompareOptions(allow_failed_decode_output_variance=True)
    )
    assert (stats.failures == 0) == bool(status)
    assert bool(issues) != bool(status)


@pytest.mark.parametrize("status", [[1, 0], [1, 1]])
@pytest.mark.parametrize("lengths", [[4], [4, 4, 4], [np.nan, 4], [-1, 4], [0.5, 4]])
def test_transport_metadata_rejects_invalid_partition(
    tmp_path: Path, status: list[int], lengths: list[float]
) -> None:
    paths = _write_pair(tmp_path, np.array(status, dtype=np.uint32), "aggregate")
    for path in paths:
        with h5py.File(path, "r+") as handle:
            handle["tb_pars"] = np.array(
                [(value,) for value in lengths], dtype=[("nTbByte", "f8")]
            )
    stats, issues = compare_h5_files(
        *paths, CompareOptions(allow_failed_decode_output_variance=True)
    )
    assert stats.failures > 0
    assert any("invalid transport metadata" in issue.reason for issue in issues)
    assert stats.semantic == 0


@pytest.mark.parametrize("form", ["fapi", "ue", "indexed", "aggregate"])
def test_missing_crc_grants_no_exemption(tmp_path: Path, form: str) -> None:
    paths = _write_pair(tmp_path, np.array([1], dtype=np.uint32), form)
    for path in paths:
        with h5py.File(path, "r+") as handle:
            del handle[{"fapi": "PDU0", "ue": "tb0_tbErr"}.get(form, "tbErr")]
    stats, issues = compare_h5_files(
        *paths, CompareOptions(allow_failed_decode_output_variance=True)
    )
    assert stats.failures > 0 and issues
    assert stats.semantic == 0


def test_payload_diagnostic_identifies_invalid_crc_evidence(tmp_path: Path) -> None:
    paths = _write_pair(tmp_path, np.array([np.nan]), "indexed")
    stats, issues = compare_h5_files(
        *paths,
        CompareOptions(allow_failed_decode_output_variance=True),
    )
    assert stats.failures > 0 and issues
    assert any(
        issue.path == "reference_TbCbs_est0" and "invalid CRC metadata" in issue.reason
        for issue in issues
    )
    assert stats.semantic == 0


@pytest.mark.parametrize(
    "form,metadata", [("indexed", "tbErr"), ("fapi", "PDU0"), ("aggregate", "tb_pars")]
)
def test_metadata_group_is_a_structured_failure(
    tmp_path: Path, form: str, metadata: str
) -> None:
    paths = _write_pair(tmp_path, np.array([1], dtype=np.uint32), form)
    for path in paths:
        with h5py.File(path, "r+") as handle:
            if metadata in handle:
                del handle[metadata]
            handle.create_group(metadata)
    stats, issues = compare_h5_files(
        *paths, CompareOptions(allow_failed_decode_output_variance=True)
    )
    assert stats.failures > 0 and issues
    assert any("expected an HDF5 dataset" in issue.reason for issue in issues)
    assert stats.semantic == 0


@pytest.mark.parametrize("name", ["tb_payload", "tb_data"])
@pytest.mark.parametrize("n_bytes", [0, 100])
def test_all_failed_crc_cannot_bypass_present_invalid_lengths(
    tmp_path: Path, name: str, n_bytes: int
) -> None:
    paths = _write_pair(tmp_path, np.array([1], dtype=np.uint32), "aggregate")
    for path in paths:
        with h5py.File(path, "r+") as handle:
            if name == "tb_data":
                handle.move("tb_payload", name)
            handle["tb_pars"] = np.array([(n_bytes,)], dtype=[("nTbByte", "u4")])
            if name == "tb_data" and n_bytes == 0:
                del handle[name]
                handle[name] = np.zeros(8, dtype=np.uint8)
    stats, issues = compare_h5_files(
        *paths, CompareOptions(allow_failed_decode_output_variance=True)
    )
    assert stats.failures > 0 and issues
    assert any("padded lengths" in issue.reason for issue in issues)
    assert stats.semantic == 0


def test_present_transport_table_requires_length_field(tmp_path: Path) -> None:
    paths = _write_pair(tmp_path, np.array([1], dtype=np.uint32), "aggregate")
    for path in paths:
        with h5py.File(path, "r+") as handle:
            handle["tb_pars"] = np.array([(4,)], dtype=[("unrelated", "u4")])
    stats, issues = compare_h5_files(
        *paths, CompareOptions(allow_failed_decode_output_variance=True)
    )
    assert stats.failures > 0
    assert any("missing nTbByte" in issue.reason for issue in issues)


def test_uci_only_empty_transport_storage_is_not_a_failed_crc_exemption(
    tmp_path: Path,
) -> None:
    paths = tmp_path / "reference.h5", tmp_path / "candidate.h5"
    for path in paths:
        with h5py.File(path, "w") as handle:
            handle["tbErr"] = np.array([0], dtype=np.uint32)
            handle["tb_pars"] = np.array(
                [(100, 0)], dtype=[("nTbByte", "u4"), ("pduBitmap", "u2")]
            )
            handle["tb_payload"] = np.empty(0, dtype=np.uint8)
            handle["tb_data"] = np.empty(0, dtype=np.uint8)
    stats, issues = compare_h5_files(
        *paths, CompareOptions(allow_failed_decode_output_variance=True)
    )
    assert stats.failures == 0 and not issues


@pytest.mark.parametrize("status", [np.array([], dtype=np.uint32), np.array([np.nan])])
def test_artifact_cli_rejects_invalid_crc_evidence(
    tmp_path: Path, status: np.ndarray
) -> None:
    reference, candidate = tmp_path / "reference", tmp_path / "candidate"
    reference.mkdir()
    candidate.mkdir()
    paths = _write_pair(tmp_path, status, "fapi")
    name = "TVnr_7201_gNB_CUPHY_s0p0.h5"
    paths[0].rename(reference / name)
    paths[1].rename(candidate / name)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "aerial_lls.validation.artifact_compare",
            "--reference",
            str(reference),
            "--candidate",
            str(candidate),
            "--output",
            str(tmp_path / "comparison.csv"),
            "--workers",
            "1",
            "--no-progress",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert "Traceback" not in result.stderr
