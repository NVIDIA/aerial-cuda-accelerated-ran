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

"""Retained Python runtime helpers perform real I/O and single-output algebra."""

import importlib
from io import StringIO
from pathlib import Path

import numpy as np
import pytest
from scipy.io import savemat

_RUNTIME_MODULES = [
    "aerial_lls.catalogs.mixed_runtime",
    "aerial_lls.regression.launch_patterns._matlab_runtime",
]


@pytest.mark.parametrize("module_name", _RUNTIME_MODULES)
def test_mat_file_load_roundtrip(module_name: str, tmp_path: Path) -> None:
    runtime = importlib.import_module(module_name)
    path = tmp_path / "synthetic.mat"
    expected = np.asarray([[1 + 2j, 3 - 4j], [5 + 6j, 7 - 8j]])
    savemat(path, {"samples": expected})
    actual = runtime.load(str(path))
    np.testing.assert_array_equal(actual["samples"], expected)
    with pytest.raises(OSError):
        runtime.load(str(tmp_path / "missing.mat"))


@pytest.mark.parametrize("module_name", _RUNTIME_MODULES)
@pytest.mark.parametrize(
    "source",
    [
        np.asarray([[4.0, 1.0], [1.0, 3.0]]),
        np.asarray([[1 + 2j, 3 - 1j], [2 + 0.5j, -4 + 1j]]),
    ],
)
def test_schur_returns_one_matrix_with_preserved_spectrum(
    module_name: str, source: np.ndarray
) -> None:
    runtime = importlib.import_module(module_name)
    original = source.copy()
    form = runtime.schur(source)
    assert isinstance(form, runtime.matlabarray)
    assert form.shape == source.shape
    assert np.iscomplexobj(form) == np.iscomplexobj(source)
    np.testing.assert_array_equal(source, original)
    np.testing.assert_allclose(np.tril(form, -1), 0, atol=1e-12)
    np.testing.assert_allclose(
        np.sort_complex(np.linalg.eigvals(form)),
        np.sort_complex(np.linalg.eigvals(source)),
        atol=1e-12,
    )
    np.testing.assert_allclose(np.linalg.norm(form), np.linalg.norm(source))


def test_mixed_fprintf_writes_string_and_file_streams(tmp_path: Path) -> None:
    runtime = importlib.import_module(_RUNTIME_MODULES[0])
    stream = StringIO()
    runtime.fprintf(stream, "value=%d\n", 7)
    assert stream.getvalue() == "value=7\n"
    path = tmp_path / "synthetic.txt"
    with path.open("w") as handle:
        runtime.fprintf(handle, "%s %.1f", "sample", 2.5)
    assert path.read_text() == "sample 2.5"


def test_mixed_fprintf_supports_writable_stream_protocol() -> None:
    runtime = importlib.import_module(_RUNTIME_MODULES[0])

    class Sink:
        def __init__(self) -> None:
            self.parts = []

        def write(self, value: str) -> None:
            self.parts.append(value)

    sink = Sink()
    runtime.fprintf(sink, "%s:%d", "sample", 3)
    assert sink.parts == ["sample:3"]


def test_mixed_fprintf_keeps_stdout_fallback(monkeypatch) -> None:
    runtime = importlib.import_module(_RUNTIME_MODULES[0])
    stream = StringIO()
    monkeypatch.setattr(runtime, "stdout", stream)
    runtime.fprintf(1, "value=%d", 9)
    assert stream.getvalue() == "value=9"


def test_launch_fprintf_existing_file_and_stdout_forms(monkeypatch) -> None:
    runtime = importlib.import_module(_RUNTIME_MODULES[1])
    destination, console = StringIO(), StringIO()
    monkeypatch.setattr(runtime, "stdout", console)
    runtime.fprintf(destination, "file=%d", 4)
    runtime.fprintf("console=%d", 5)
    assert destination.getvalue() == "file=4"
    assert console.getvalue() == "console=5"


@pytest.mark.parametrize("module_name", _RUNTIME_MODULES)
def test_real_schur_preserves_conjugate_pair_block(module_name: str) -> None:
    runtime = importlib.import_module(module_name)
    form = runtime.schur(np.asarray([[0.0, -1.0], [1.0, 0.0]]))
    assert form.shape == (2, 2)
    assert not np.iscomplexobj(form)
    assert abs(np.asarray(form)[1, 0]) > 0
    np.testing.assert_allclose(
        np.sort_complex(np.linalg.eigvals(form)), [-1j, 1j], atol=1e-12
    )
