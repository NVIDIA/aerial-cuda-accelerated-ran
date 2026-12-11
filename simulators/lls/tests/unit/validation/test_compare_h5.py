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

"""Regression coverage for semantic HDF5 artifact comparison."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from aerial_lls.fronthaul.oranFL2FX import oranFL2FX
from aerial_lls.validation.compare_h5 import (
    CompareOptions,
    CompareStats,
    _compare_numeric,
    compare_h5_files,
)
from aerial_lls.validation.compare_options import (
    PUCCH_COMPARE_OPTIONS,
    ulmix_compare_options,
)
from tests._paths import PROJECT_ROOT


def _complex_fp16(values) -> np.ndarray:
    source = np.asarray(values, dtype=np.complex64)
    output = np.empty(source.shape, dtype=[("re", "<f2"), ("im", "<f2")])
    output["re"] = source.real.astype(np.float16)
    output["im"] = source.imag.astype(np.float16)
    return output


def _failed_pair(
    root: Path,
    candidate_values: np.ndarray | None,
    *,
    reference_values: np.ndarray | None = None,
    candidate_crc: int = 1,
    form: str = "indexed",
) -> tuple[Path, Path]:
    reference, candidate = root / "reference.h5", root / "candidate.h5"
    if reference_values is None:
        reference_values = np.zeros(64, dtype=np.uint8)
    for path, payload, crc in (
        (reference, reference_values, 1),
        (candidate, candidate_values, candidate_crc),
    ):
        with h5py.File(path, "w") as handle:
            if form == "fapi":
                handle["PDU0"] = np.asarray([(crc,)], dtype=[("tbErr", "u1")])
                name = "PDU0_payload"
            elif form == "ue":
                handle["tb0_tbErr"] = np.asarray([crc], dtype=np.uint8)
                name = "tb0_payload"
            else:
                handle["tbErr"] = np.asarray([crc], dtype=np.uint8)
                name = "reference_TbCbs_est0"
            if payload is not None:
                handle[name] = payload
    return reference, candidate


@pytest.mark.parametrize(
    "candidate,strict",
    [
        (np.empty(0, dtype=np.float64), False),
        (np.ones((8, 8), dtype=np.uint8), False),
        (None, False),
        (np.ones(64, dtype=np.float64), True),
        (np.asarray([b"x"] * 64), False),
    ],
)
@pytest.mark.parametrize("form", ["indexed", "ue", "fapi"])
def test_failed_crc_payload_still_requires_layout(
    tmp_path: Path, candidate: np.ndarray | None, strict: bool, form: str
) -> None:
    reference, candidate_path = _failed_pair(tmp_path, candidate, form=form)
    stats, issues = compare_h5_files(
        reference,
        candidate_path,
        CompareOptions(
            allow_failed_decode_output_variance=True,
            strict_dtype=strict,
        ),
    )
    assert stats.failures > 0
    assert issues


@pytest.mark.parametrize("dtype", [np.uint8, np.float64])
def test_failed_crc_exempts_only_payload_values(tmp_path: Path, dtype: type) -> None:
    reference, candidate = _failed_pair(tmp_path, np.ones(64, dtype=dtype))
    stats, issues = compare_h5_files(
        reference, candidate, CompareOptions(allow_failed_decode_output_variance=True)
    )
    assert stats.failures == 0 and not issues
    assert stats.semantic == 1
    _failed_pair(tmp_path, np.ones(64, dtype=dtype), candidate_crc=0)
    stats, issues = compare_h5_files(
        reference, candidate, CompareOptions(allow_failed_decode_output_variance=True)
    )
    assert stats.failures > 0
    assert any(issue.path == "reference_TbCbs_est0" for issue in issues)


def test_failed_crc_compound_payload_preserves_field_shapes(tmp_path: Path) -> None:
    reference, candidate = _failed_pair(
        tmp_path,
        np.ones(4, dtype=[("bits", "u1", (8,))]),
        reference_values=np.zeros(4, dtype=[("bits", "u1", (16,))]),
    )
    stats, issues = compare_h5_files(
        reference, candidate, CompareOptions(allow_failed_decode_output_variance=True)
    )
    assert stats.failures > 0 and issues


@pytest.mark.parametrize("name", ["reference_TbCbs_est", "tb_data", "tb_payload"])
def test_failed_crc_aggregate_respects_strict_storage_and_successful_slices(
    tmp_path: Path, name: str
) -> None:
    reference, candidate = tmp_path / "reference.h5", tmp_path / "candidate.h5"
    length = 8 if name == "tb_data" else 4
    for path, dtype in ((reference, np.uint8), (candidate, np.float64)):
        with h5py.File(path, "w") as handle:
            handle["tbErr"] = np.asarray([1, 0], dtype=np.uint8)
            handle["reference_TbCbs_est0"] = np.zeros(4, dtype=np.uint8)
            handle["reference_TbCbs_est1"] = np.zeros(4, dtype=np.uint8)
            handle["tb_pars"] = np.asarray([(4,), (4,)], dtype=[("nTbByte", "u4")])
            handle[name] = np.asarray(
                [int(path == candidate)] * length + [0] * length, dtype=dtype
            )
    stats, issues = compare_h5_files(
        reference,
        candidate,
        CompareOptions(allow_failed_decode_output_variance=True, strict_dtype=True),
    )
    assert any(issue.path == name for issue in issues)
    stats, issues = compare_h5_files(
        reference, candidate, CompareOptions(allow_failed_decode_output_variance=True)
    )
    assert stats.failures == 0 and not issues
    with h5py.File(candidate, "r+") as handle:
        handle[name][-1] = 1
    stats, issues = compare_h5_files(
        reference, candidate, CompareOptions(allow_failed_decode_output_variance=True)
    )
    assert any(issue.path == name for issue in issues)


# Literal decisions pin component-wise NaN and signed-infinity handling as well
# as the existing relative-RMS policy for all retained finite components.
_COMPLEX_COMPARISONS = [
    pytest.param([1 + 2j], [1 + 2j], True, id="finite-exact"),
    pytest.param([1 + 2j], [1.00001 + 2j], True, id="finite-tolerant"),
    pytest.param([1 + 2j], [1.01 + 2j], False, id="finite-mismatch"),
    pytest.param(
        [complex(np.inf, 1)], [complex(np.inf, 2)], False, id="inf-real-finite-imag"
    ),
    pytest.param(
        [complex(np.nan, 1)], [complex(np.nan, 2)], False, id="nan-real-finite-imag"
    ),
    pytest.param(
        [complex(1, np.inf)], [complex(2, np.inf)], False, id="finite-real-inf-imag"
    ),
    pytest.param(
        [complex(1, np.nan)], [complex(2, np.nan)], False, id="finite-real-nan-imag"
    ),
    pytest.param([complex(np.inf, 1)], [complex(-np.inf, 1)], False, id="inf-sign"),
    pytest.param([complex(np.nan, 1)], [complex(1, np.nan)], False, id="nan-location"),
    pytest.param(
        [complex(np.nan, np.inf)],
        [complex(np.nan, -np.inf)],
        False,
        id="nan-with-inf-sign",
    ),
    pytest.param(
        [complex(np.nan, np.inf)],
        [complex(np.inf, np.nan)],
        False,
        id="all-nonfinite-location",
    ),
    pytest.param([complex(np.inf, 1)], [complex(np.inf, 1)], True, id="inf-match"),
    pytest.param([complex(np.nan, 1)], [complex(np.nan, 1)], True, id="nan-match"),
    pytest.param(
        [complex(np.nan, -np.inf)],
        [complex(np.nan, -np.inf)],
        True,
        id="all-nonfinite-match",
    ),
    pytest.param(
        [complex(np.inf, 1)],
        [complex(np.inf, 1.00001)],
        True,
        id="partial-rms-tolerant",
    ),
    pytest.param(
        [complex(np.nan, 1)], [complex(np.nan, 1.01)], False, id="partial-rms-outside"
    ),
    pytest.param(
        [complex(np.inf, 0)],
        [complex(np.inf, 1e-12)],
        False,
        id="partial-zero-reference",
    ),
    pytest.param(
        [3 + 4j, complex(np.nan, 1)],
        [3 + 4j, complex(np.nan, 2)],
        False,
        id="mixed-mismatch",
    ),
    pytest.param(
        [3 + 4j, complex(np.inf, 1)],
        [3 + 4j, complex(np.inf, 1.00001)],
        True,
        id="mixed-tolerant",
    ),
    pytest.param([], [], True, id="empty"),
]


@pytest.mark.parametrize("reference,candidate,accepted", _COMPLEX_COMPARISONS)
def test_numeric_complex_components(reference, candidate, accepted) -> None:
    stats = CompareStats()
    issues = []
    _compare_numeric(
        np,
        np.asarray(reference, dtype=np.complex128),
        np.asarray(candidate, dtype=np.complex128),
        "z",
        stats,
        issues,
        CompareOptions(),
    )
    assert (stats.failures == 0) is accepted
    assert bool(issues) is not accepted
    assert stats.exact + stats.tolerant == int(accepted)


@pytest.mark.parametrize("compound", [False, True], ids=["native", "compound"])
@pytest.mark.parametrize("reference,candidate,accepted", _COMPLEX_COMPARISONS)
def test_hdf5_complex_components_and_cli(
    tmp_path: Path, compound, reference, candidate, accepted
) -> None:
    paths = [tmp_path / "reference.h5", tmp_path / "candidate.h5"]
    for path, values in zip(paths, (reference, candidate), strict=True):
        data = np.asarray(values, dtype=np.complex128)
        if compound:
            fields = np.empty(data.shape, dtype=[("re", "<f8"), ("im", "<f8")])
            fields["re"], fields["im"] = data.real, data.imag
            data = fields
        with h5py.File(path, "w") as handle:
            handle["z"] = data
    stats, issues = compare_h5_files(*paths, CompareOptions())
    assert (stats.failures == 0) is accepted
    assert bool(issues) is not accepted
    result = subprocess.run(
        [sys.executable, "-m", "aerial_lls.validation.compare_h5", *map(str, paths)],
        capture_output=True,
        text=True,
        check=False,
        cwd=PROJECT_ROOT / "src",
    )
    assert result.returncode == (0 if accepted else 1), result.stdout + result.stderr


@pytest.mark.parametrize("nonfinite", [np.inf, np.nan])
@pytest.mark.parametrize(
    "options",
    [
        CompareOptions(zero_ref_atol=0.02),
        CompareOptions(absolute_rms_tolerances=(("z", 0.02),)),
        CompareOptions(rms_rtol=0.02),
    ],
)
def test_partial_complex_honors_configured_tolerance(nonfinite, options) -> None:
    stats = CompareStats()
    issues = []
    _compare_numeric(
        np,
        np.asarray([complex(nonfinite, 1)]),
        np.asarray([complex(nonfinite, 1.01)]),
        "z",
        stats,
        issues,
        options,
    )
    assert stats.failures == 0
    assert stats.tolerant == 1
    assert not issues


def _write_pair(
    root: Path, reference_values: np.ndarray, candidate_values: np.ndarray
) -> tuple[Path, Path]:
    reference = root / "reference.h5"
    candidate = root / "candidate.h5"
    with h5py.File(reference, "w") as handle:
        handle["X_ULPIA_input_fp16"] = reference_values
    with h5py.File(candidate, "w") as handle:
        handle["X_ULPIA_input_fp16"] = candidate_values
    return reference, candidate


def _write_integer_pair(
    root: Path,
    dataset: str,
    field: str,
    reference_values: list[int],
    candidate_values: list[int],
) -> tuple[Path, Path]:
    dtype = np.dtype([(field, "<i2")])
    reference_data = np.asarray([(value,) for value in reference_values], dtype=dtype)
    candidate_data = np.asarray([(value,) for value in candidate_values], dtype=dtype)
    reference = root / "reference.h5"
    candidate = root / "candidate.h5"
    with h5py.File(reference, "w") as handle:
        handle[dataset] = reference_data
    with h5py.File(candidate, "w") as handle:
        handle[dataset] = candidate_data
    return reference, candidate


def test_pucch_fapi_snr_accepts_only_one_lsb(tmp_path: Path) -> None:
    reference, candidate = _write_integer_pair(
        root=tmp_path,
        dataset="IND37",
        field="SNR",
        reference_values=[13337, 13372],
        candidate_values=[13336, 13373],
    )

    for options in (
        PUCCH_COMPARE_OPTIONS,
        ulmix_compare_options("TVnr_ULMIX_8738_gNB_FAPI_s0.h5", 8738),
    ):
        stats, issues = compare_h5_files(reference, candidate, options)
        assert stats.tolerant == 1
        assert stats.failures == 0
        assert not issues

    _write_integer_pair(
        root=tmp_path,
        dataset="IND37",
        field="SNR",
        reference_values=[13337],
        candidate_values=[13335],
    )
    stats, issues = compare_h5_files(reference, candidate, PUCCH_COMPARE_OPTIONS)
    assert stats.tolerant == 0
    assert stats.failures == 1
    assert issues[0].path == "IND37.SNR"
    assert "max_abs=2" in issues[0].reason


def test_pucch_fapi_snr_allowance_is_path_specific(tmp_path: Path) -> None:
    options = CompareOptions(integer_absolute_tolerances=((r"IND\d+\.SNR", 1),))
    for dataset, field in (("PDU37", "SNR"), ("IND37", "RSRP")):
        reference, candidate = _write_integer_pair(
            root=tmp_path,
            dataset=dataset,
            field=field,
            reference_values=[100],
            candidate_values=[101],
        )
        stats, issues = compare_h5_files(reference, candidate, options)
        assert stats.tolerant == 0
        assert stats.failures == 1
        assert issues[0].path == f"{dataset}.{field}"


def test_source_less_x72_accepts_sparse_matlab_fp16_signatures(
    tmp_path: Path,
) -> None:
    reference_values = np.zeros(2000, dtype=np.complex64)
    candidate_values = reference_values.copy()
    reference_values[0] = 0.5
    candidate_values[0] = 1.0
    reference_values[1] = 1j * np.float16(0.7373046875)
    candidate_values[1] = 1j * np.float16(0.73779296875)
    reference, candidate = _write_pair(
        tmp_path,
        _complex_fp16(reference_values),
        _complex_fp16(candidate_values),
    )

    stats, issues = compare_h5_files(reference, candidate)

    assert stats.semantic == 1
    assert stats.failures == 0
    assert not issues


def test_source_less_x72_rejects_dense_adjacent_drift(tmp_path: Path) -> None:
    reference_values = np.ones(1000, dtype=np.float16)
    candidate_values = reference_values.copy()
    candidate_values[:100] = np.nextafter(candidate_values[:100], np.float16(np.inf))
    reference, candidate = _write_pair(tmp_path, reference_values, candidate_values)

    stats, issues = compare_h5_files(reference, candidate)

    assert stats.semantic == 0
    assert stats.failures == 1
    assert issues


def test_source_less_x72_rejects_unrecognized_fp16_difference(
    tmp_path: Path,
) -> None:
    reference, candidate = _write_pair(
        tmp_path,
        np.asarray([0.5], dtype=np.float16),
        np.asarray([0.75], dtype=np.float16),
    )

    stats, issues = compare_h5_files(reference, candidate)

    assert stats.semantic == 0
    assert stats.failures == 1
    assert issues


def test_named_complex_fp16_accepts_matlab_power_boundary_halving(
    tmp_path: Path,
) -> None:
    dtype = np.dtype([("re", "<f2"), ("im", "<f2")])
    reference = tmp_path / "reference.h5"
    candidate = tmp_path / "candidate.h5"
    with h5py.File(reference, "w") as handle:
        handle["Xtf"] = np.asarray([(0.5, -0.125), (0.75, 0.25)], dtype=dtype)
    with h5py.File(candidate, "w") as handle:
        handle["Xtf"] = np.asarray([(1.0, -0.25), (0.75, 0.5)], dtype=dtype)

    stats, issues = compare_h5_files(
        reference,
        candidate,
        CompareOptions(matlab_hdf5_fp16_datasets=("Xtf",)),
    )

    assert stats.semantic == 1
    assert stats.failures == 0
    assert not issues


@pytest.mark.parametrize(
    "candidate_shape,candidate_value,expected_failures",
    [((1, 4), 1.00025, 0), ((4, 1), 1.00024, 1)],
)
def test_fixed_point_iq_uses_fp16_companion_waveform(
    tmp_path: Path,
    candidate_shape: tuple[int, int],
    candidate_value: float,
    expected_failures: int,
) -> None:
    reference = tmp_path / "reference.h5"
    candidate = tmp_path / "candidate.h5"
    reference_source = np.asarray([1.00024 + 0.0j])
    candidate_source = np.asarray([candidate_value + 0.0j])
    with h5py.File(reference, "w") as handle:
        handle["X_tf_fp16"] = _complex_fp16(reference_source)
        handle["X_tf_fx"] = oranFL2FX(reference_source, 16, 2**11)
    with h5py.File(candidate, "w") as handle:
        handle["X_tf_fp16"] = _complex_fp16(candidate_source)
        handle["X_tf_fx"] = oranFL2FX(candidate_source, 16, 2**11).reshape(
            candidate_shape
        )

    stats, issues = compare_h5_files(reference, candidate)

    assert stats.failures == expected_failures
    assert [issue.path for issue in issues] == (
        ["X_tf_fx"] if expected_failures else []
    )


@pytest.mark.parametrize(
    "candidate_fields,expected_failures",
    [
        ((("b", "<u4"), ("a", "<u4", (2,))), 0),
        ((("a", "<u4", (2,)), ("b", "<i2")), 1),
        ((("a", "<u4", (3,)), ("b", "<u4")), 1),
        ((("a", "<u4", (2,)), ("c", "<u4")), 1),
    ],
)
def test_strict_dtype_matches_compound_members_by_name(
    tmp_path: Path, candidate_fields: tuple, expected_failures: int
) -> None:
    reference, candidate = tmp_path / "reference.h5", tmp_path / "candidate.h5"
    for path, fields in (
        (reference, (("a", "<u4", (2,)), ("b", "<u4"))),
        (candidate, candidate_fields),
    ):
        with h5py.File(path, "w") as handle:
            handle["PDU1"] = np.zeros(1, dtype=list(fields))
    stats, issues = compare_h5_files(
        reference, candidate, CompareOptions(strict_dtype=True)
    )
    assert stats.failures == expected_failures, issues


@pytest.mark.parametrize("projection", ["source", "named"])
def test_strict_dtype_rejects_storage_mismatch_before_projection(
    tmp_path: Path, projection: str
) -> None:
    reference, candidate = tmp_path / "reference.h5", tmp_path / "candidate.h5"
    dataset = "X_ULPIA_input_fp16" if projection == "source" else "DBT_real"
    for path, dtype in ((reference, np.float32), (candidate, np.float64)):
        with h5py.File(path, "w") as handle:
            handle[dataset] = np.asarray([0.5], dtype=dtype)
            if projection == "source":
                handle["X_ULPIA_input"] = np.asarray([0.5], dtype=np.float64)
    options = CompareOptions(matlab_hdf5_fp16_datasets=("DBT_real",))
    stats, issues = compare_h5_files(reference, candidate, options)
    assert stats.failures == 0, issues
    options.strict_dtype = True
    stats, issues = compare_h5_files(reference, candidate, options)
    assert stats.failures == 1
    assert issues[0].path == dataset and "dtype mismatch" in issues[0].reason


@pytest.mark.parametrize(
    "storage,expected_failures",
    [
        ("enum", 1),
        ("enum_values", 1),
        ("enum_equal", 0),
        ("compound_enum", 1),
        ("array_enum", 1),
        ("vlen", 1),
    ],
)
def test_strict_dtype_compares_hdf5_storage_metadata(
    tmp_path: Path, storage: str, expected_failures: int
) -> None:
    reference, candidate = tmp_path / "reference.h5", tmp_path / "candidate.h5"
    enum = h5py.enum_dtype({"off": 0, "on": 1}, basetype="i4")
    different_enum = h5py.enum_dtype({"off": 0, "unknown": 1}, basetype="i4")
    types = {
        "enum": (enum, np.dtype("i4")),
        "enum_values": (enum, different_enum),
        "enum_equal": (enum, enum),
        "compound_enum": (np.dtype([("state", enum)]), np.dtype([("state", "i4")])),
        "array_enum": (
            np.dtype([("state", enum, (2,))]),
            np.dtype([("state", "i4", (2,))]),
        ),
        "vlen": (h5py.vlen_dtype(np.dtype("f4")), h5py.vlen_dtype(np.dtype("f8"))),
    }
    for path, dtype in zip((reference, candidate), types[storage], strict=True):
        with h5py.File(path, "w") as handle:
            if storage == "vlen":
                dataset = handle.create_dataset("values", (1,), dtype=dtype)
                dataset[0] = np.asarray([0.5])
            else:
                handle["values"] = np.ones(1, dtype=dtype)
    stats, issues = compare_h5_files(
        reference, candidate, CompareOptions(strict_dtype=True)
    )
    assert stats.failures == expected_failures, issues
    if expected_failures:
        assert issues[0].path == "values" and "dtype mismatch" in issues[0].reason
