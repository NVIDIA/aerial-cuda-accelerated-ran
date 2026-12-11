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

"""Focused CLI and verifier regressions; run with pytest inside the Aerial container.

Set GPU3GPPCHAN_EXAMPLES_DIR to the directory containing the built examples.
"""

import os
import re
from pathlib import Path
import subprocess
from typing import Protocol, TypeAlias

import h5py
import numpy as np
import pytest

from verify_cdl import verify_cdl
from verify_chan_common import find_ant_loc, validated_tap_layout
from verify_tdl import verify_tdl
from verify_tdl_cdl import verify_k_factor


class ChannelGenerator(Protocol):
    """Run a channel example with typed CLI values and an optional success check."""

    def __call__(self, model: str, *flags: str | int | float,
                 success: bool = True) -> subprocess.CompletedProcess[str]:
        ...


GeneratedChannel: TypeAlias = tuple[ChannelGenerator, Path]


@pytest.fixture
def generate(tmp_path: Path) -> GeneratedChannel:
    configured_examples = os.environ.get("GPU3GPPCHAN_EXAMPLES_DIR")
    if not configured_examples:
        pytest.fail("Set GPU3GPPCHAN_EXAMPLES_DIR to the built examples directory")
    examples = Path(configured_examples).resolve()

    def run(model: str, *flags: str | int | float,
            success: bool = True) -> subprocess.CompletedProcess[str]:
        exe = examples / f"{model}_chan/{model}_chan_ex"
        if not exe.is_file():
            pytest.fail(f"Build the channel examples first: {exe}")
        antennas = (["-t", "2", "2"] if model == "tdl" else
                    ["-t", "1", "1", "1", "2", "1", "-r", "1", "1", "1", "2", "1"])
        result = subprocess.run([str(exe), *antennas, "-l", "64", "-n", "1", "-m", "2", "-d",
                                 *map(str, flags)], cwd=tmp_path, text=True, capture_output=True)
        if success:
            assert result.returncode == 0, result.stdout + result.stderr
        return result

    return run, tmp_path


@pytest.mark.parametrize("model,flags", [("tdl", []), ("tdl", ["-a"]), ("cdl", [])])
def test_omitted_profile_and_spread_preserve_a30(
    generate: GeneratedChannel, model: str, flags: list[str],
) -> None:
    run, directory = generate
    run(model, *flags)
    with h5py.File(next(directory.glob("*.h5"))) as data:
        cfg = data[f"{model}Cfg"][0]
        assert int(cfg["delayProfile"]) == ord("A")
        assert float(cfg["delaySpread"]) == 30.0


@pytest.mark.parametrize("model", ["tdl", "cdl"])
def test_k_variants_keep_distinct_dumps(generate: GeneratedChannel, model: str) -> None:
    run, directory = generate
    full = ["-a"] if model == "tdl" else []
    for k in [0, 10, 10.000001]:
        run(model, *full, "-P", "D", "-S", 30, "-K", k)
    files = list(directory.glob("*.h5"))
    assert len(files) == 3
    values = []
    for path in files:
        with h5py.File(path) as data:
            values.append(float(data["kFactorDb"][0]))
    assert sorted(values) == sorted(float(np.float32(k)) for k in [0, 10, 10.000001])


@pytest.mark.parametrize("model", ["tdl", "cdl"])
@pytest.mark.parametrize("k", [None, 10.0])
def test_fractional_spreads_keep_distinct_dumps(
    generate: GeneratedChannel, model: str, k: float | None,
) -> None:
    run, directory = generate
    full = ["-a"] if model == "tdl" else []
    # Adjacent float32 spreads must stay distinct as well as 30.1 versus 30.9 ns.
    close_spread = float(np.nextafter(np.float32(30.1), np.float32(np.inf)))
    spreads = [0.0, 30.0, 30.1, close_spread, 30.9]
    for spread in spreads:
        if k is None:
            run(model, *full, "-P", "D", "-S", spread)
        else:
            run(model, *full, "-P", "D", "-S", spread, "-K", k)
    files = list(directory.glob("*.h5"))
    assert len(files) == len(spreads)
    stored_spreads = []
    for path in files:
        with h5py.File(path) as data:
            stored_spread = float(data[f"{model}Cfg"][0]["delaySpread"])
        match = re.search(r"_D([^_]+)_dopp", path.name)
        assert match is not None
        assert float(np.float32(match[1])) == stored_spread
        if stored_spread in (0.0, 30.0):
            assert match[1] == str(int(stored_spread))
        stored_spreads.append(stored_spread)
    assert sorted(stored_spreads) == sorted(float(np.float32(value)) for value in spreads)


def test_full_and_simplified_d_keep_distinct_dumps(generate: GeneratedChannel) -> None:
    run, directory = generate
    run("tdl", "-P", "D", "-S", 30)
    run("tdl", "-a", "-P", "D", "-S", 30)
    assert len(list(directory.glob("*.h5"))) == 2


@pytest.mark.parametrize("model", ["tdl", "cdl"])
def test_half_sample_boundary(generate: GeneratedChannel, model: str) -> None:
    run, directory = generate
    full = ["-a"] if model == "tdl" else []
    run(model, *full, "-P", "D", "-S", "33.24354934692383")
    verifier = verify_tdl if model == "tdl" else verify_cdl
    result = verifier(str(next(directory.glob("*.h5"))))
    assert np.max(np.abs(result[:, 2:])) < 0.002


@pytest.mark.parametrize("model", ["tdl", "cdl"])
@pytest.mark.parametrize("k", [-100, 100])
@pytest.mark.parametrize("profile", ["D", "E"])
@pytest.mark.parametrize("half", [False, True])
def test_supported_k_boundaries(
    generate: GeneratedChannel, model: str, k: int, profile: str, half: bool,
) -> None:
    run, directory = generate
    full = ["-a"] if model == "tdl" else []
    precision = ["-p"] if half else []
    run(model, *full, *precision, "-P", profile, "-S", 0, "-K", k)
    verify_k_factor(next(directory.glob("*.h5")), k)


@pytest.mark.parametrize("model", ["tdl", "cdl"])
@pytest.mark.parametrize("k", [-390, -101, 101, 430])
def test_k_outside_supported_range_is_rejected(
    generate: GeneratedChannel, model: str, k: int,
) -> None:
    run, directory = generate
    full = ["-a"] if model == "tdl" else []
    result = run(model, *full, "-P", "D", "-S", 0, "-K", k, success=False)
    assert result.returncode != 0
    assert "[-100, 100]" in result.stderr
    assert not list(directory.glob("*.h5"))


def test_simplified_k_error_explains_full_profile_flag(generate: GeneratedChannel) -> None:
    run, _ = generate
    result = run("tdl", "-P", "D", "-K", 6, success=False)
    assert result.returncode != 0
    assert "add -a" in result.stderr


@pytest.mark.parametrize("n_bs", [1, 2, 4, 8])
@pytest.mark.parametrize("n_ue", [1, 2, 4, 8])
@pytest.mark.parametrize("spread", [10, 30])
@pytest.mark.parametrize("swap", [False, True])
def test_simplified_d_antenna_matrices(
    generate: GeneratedChannel, n_bs: int, n_ue: int, spread: int, swap: bool,
) -> None:
    run, directory = generate
    direction = ["-s"] if swap else []
    run("tdl", "-P", "D", "-S", spread, "-t", n_bs, n_ue, *direction)
    result = verify_tdl(str(next(directory.glob("*.h5"))))
    assert np.max(np.abs(result[:, 2:])) < 0.002


def test_simplified_d_first_tap_statistical_k(generate: GeneratedChannel) -> None:
    run, directory = generate
    # Independent links provide an ensemble at t=0: prescribed LOS phase is
    # unity for SISO, while the first-tap diffuse component has zero mean.
    run("tdl", "-P", "D", "-S", 30, "-t", 1, 1, "-u", 2048, "-l", 0, "-m", 0)
    with h5py.File(next(directory.glob("*.h5"))) as data:
        values = data["timeChan"][()]
        n_taps = len(data["firNzIdx"])
        samples = (values["re"] + 1j * values["im"]).reshape(2048, -1, n_taps)[:, 0, 0]
    los_power = abs(np.mean(samples)) ** 2
    diffuse_power = np.mean(abs(samples - np.mean(samples)) ** 2)
    measured_k = 10 * np.log10(los_power / diffuse_power)
    # TS 38.141-2 J.2.1 specifies -0.2 / -12.4 dB at the first tap.
    assert measured_k == pytest.approx(12.2, abs=0.5)


@pytest.mark.parametrize("flags", [["-a", "-P", "D"], ["-P", "E", "-a"]])
def test_angle_preset_rejects_conflicting_profile(
    generate: GeneratedChannel, flags: list[str],
) -> None:
    run, directory = generate
    result = run("cdl", *flags, "-c", 1, "-u", 8, success=False)
    assert result.returncode != 0
    assert "conflicts with -P" in result.stderr
    assert not list(directory.glob("*.h5"))


def test_requested_k_requires_metadata_and_rejects_substitution(tmp_path: Path) -> None:
    path = tmp_path / "missing.h5"
    with h5py.File(path, "w"):
        pass
    with pytest.raises(ValueError, match="requires a kFactorDb dataset"):
        verify_k_factor(path, 10)
    with h5py.File(path, "a") as data:
        data.create_dataset("kFactorDb", data=[0.0])
    with pytest.raises(AssertionError, match="differs from the requested"):
        verify_k_factor(path, 10)


@pytest.mark.parametrize("bin_index", [2, 3])
def test_tap_layout_accepts_half_sample_arithmetic_uncertainty(bin_index: int) -> None:
    data = {"firNzIdx": np.array([0, bin_index]), "firNzTapMap": np.array([0, 1])}
    indices, mapping, _ = validated_tap_layout(data, np.array([0.0, 2.500000014]), 1e9)
    assert mapping.tolist() == [1, bin_index + 1]
    assert indices.tolist() == [0, bin_index]


def test_tap_layout_rejects_physically_wrong_bin() -> None:
    data = {"firNzIdx": np.array([0, 4]), "firNzTapMap": np.array([0, 1])}
    with pytest.raises(ValueError, match="disagrees with physical"):
        validated_tap_layout(data, np.array([0.0, 2.500000014]), 1e9)


@pytest.mark.parametrize("profile", ["A", "D", "E"])
def test_cdl_panel_group_spatial_phase(generate: GeneratedChannel, profile: str) -> None:
    run, directory = generate
    # Both ends have horizontal/vertical panel groups; native default group
    # spacings are nonzero. Diffuse rays and LOS rays exercise the spatial phase.
    run("cdl", "-P", profile, "-S", 30,
        "-t", 2, 2, 1, 1, 1, "-r", 2, 2, 1, 1, 1)
    result = verify_cdl(str(next(directory.glob("*.h5"))))
    assert np.max(np.abs(result[:, 2:])) < 0.002


@pytest.mark.parametrize("shape", [[1, 1, 2, 3, 2], [2, 3, 2, 3, 2]])
def test_antenna_location_covers_groups_elements_and_polarization(shape: list[int]) -> None:
    expected = [(mg, ng, m, n, p)
                for mg in range(1, shape[0] + 1) for ng in range(1, shape[1] + 1)
                for m in range(1, shape[2] + 1) for n in range(1, shape[3] + 1)
                for p in range(1, shape[4] + 1)]
    assert [find_ant_loc(index, np.array(shape)) for index in range(1, len(expected) + 1)] == expected
