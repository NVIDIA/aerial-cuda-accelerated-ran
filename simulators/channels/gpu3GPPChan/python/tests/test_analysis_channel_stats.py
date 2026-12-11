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

"""Unit tests for statistical-channel analysis helpers."""

import os
import subprocess
import sys
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import h5py
import numpy as np
import pytest

CHANNEL_UTIL_DIR = Path(__file__).resolve().parents[2] / "util"
sys.path.insert(0, str(CHANNEL_UTIL_DIR))

from analysis_channel_stats import (  # noqa: E402  # pylint: disable=wrong-import-position
    ActiveLinkParams,
    H5ChannelAnalyzer,
    ISACConfig,
    SimConfig,
    SystemLevelConfig,
)


def _write_isac_calibration_paths(
        h5_path: Path,
        channel_group: str,
        group_ids: np.ndarray,
        delays_ns: np.ndarray) -> None:
    """Write a minimal generated-path group for ISAC spread analysis."""
    path_count = len(group_ids)
    with h5py.File(h5_path, "w") as h5_file:
        path_group = h5_file.create_group(
            f"topology/{channel_group}/calibrationPaths"
        )
        path_group.create_dataset("group_id", data=group_ids)
        path_group.create_dataset("delay_ns", data=delays_ns)
        path_group.create_dataset("power", data=np.ones(path_count))
        for name in ("aod_deg", "zod_deg", "aoa_deg", "zoa_deg"):
            path_group.create_dataset(name, data=np.arange(path_count) * 10.0)


def test_all_interference_free_ues_report_infinite_sir(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """Represent an all-interference-free deployment with positive infinity."""
    analyzer = H5ChannelAnalyzer("unused.h5")
    analyzer.active_link_params = [
        ActiveLinkParams(cid=0, uid=0, link_idx=0, lsp_read_idx=0)
    ]
    analyzer.link_params = [SimpleNamespace(pathloss=80.0, sf=0.0)]
    monkeypatch.setattr(
        analyzer,
        "_compute_serving_assignments",
        lambda _method: {0: 0},
    )
    monkeypatch.setattr(
        analyzer,
        "get_antenna_gain_for_cell",
        lambda *_args, **_kwargs: 0.0,
    )

    assert analyzer.compute_wideband_sir() == float("inf")


def test_missing_serving_signal_reports_zero_sir(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep zero as the sentinel when no serving signal can be determined."""
    analyzer = H5ChannelAnalyzer("unused.h5")
    analyzer.active_link_params = []
    analyzer.link_params = []
    monkeypatch.setattr(
        analyzer,
        "_compute_serving_assignments",
        lambda _method: {0: 0},
    )

    assert analyzer.compute_wideband_sir() == 0.0


def test_isac_target_spreads_use_generated_paths(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch) -> None:
    """Measure a target channel from coupled ISAC paths, not comm clusters."""
    h5_path = tmp_path / "target.h5"
    _write_isac_calibration_paths(
        h5_path,
        "isacTargetLinks",
        np.array([0, 0], dtype=np.uint32),
        np.array([0.0, 10.0]),
    )
    with h5py.File(h5_path, "r+") as h5_file:
        h5_file["topology/isacTargetLinks/calibrationPaths/power"][:] = [1.0, 3.0]

    analyzer = H5ChannelAnalyzer(str(h5_path), isac_channel_type="target")
    monkeypatch.setattr(analyzer, "_save_spreads_to_json", lambda *_args: None)

    spreads = analyzer.analyze_delay_and_angle_spreads_isac()

    assert spreads["DS"] == pytest.approx([np.sqrt(18.75)])
    for metric_name in ("ASD", "ZSD", "ASA", "ZSA"):
        assert spreads[metric_name] == pytest.approx([np.sqrt(18.75)])


def test_isac_background_spreads_are_grouped_per_reference_point(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch) -> None:
    """Produce one background spread sample for each monostatic RP."""
    h5_path = tmp_path / "background.h5"
    _write_isac_calibration_paths(
        h5_path,
        "isacBackgroundLinks",
        np.array([0, 0, 1, 1, 2, 2], dtype=np.uint32),
        np.array([0.0, 10.0, 0.0, 20.0, 0.0, 30.0]),
    )

    analyzer = H5ChannelAnalyzer(str(h5_path), isac_channel_type="background")
    monkeypatch.setattr(analyzer, "_save_spreads_to_json", lambda *_args: None)

    spreads = analyzer.analyze_delay_and_angle_spreads_isac()

    assert spreads["DS"] == pytest.approx([5.0, 10.0, 15.0])
    for metric_name in ("ASD", "ZSD", "ASA", "ZSA"):
        assert len(spreads[metric_name]) == 3


def test_isac_spread_analysis_rejects_legacy_h5_without_generated_paths(
        tmp_path: Path) -> None:
    """Do not substitute communication clusters for an ISAC channel."""
    h5_path = tmp_path / "legacy.h5"
    with h5py.File(h5_path, "w"):
        pass

    analyzer = H5ChannelAnalyzer(str(h5_path), isac_channel_type="target")

    with pytest.raises(ValueError, match="calibrationPaths are missing"):
        analyzer.analyze_delay_and_angle_spreads_isac()


def test_isac_spread_analysis_accepts_current_empty_channel(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch) -> None:
    """Represent a current channel with no surviving paths as empty metrics."""
    h5_path = tmp_path / "empty.h5"
    with h5py.File(h5_path, "w") as h5_file:
        group = h5_file.create_group("topology/isacTargetLinks")
        group.create_dataset("calibration_paths_schema_version", data=1)

    analyzer = H5ChannelAnalyzer(str(h5_path), isac_channel_type="target")
    monkeypatch.setattr(analyzer, "_save_spreads_to_json", lambda *_args: None)

    spreads = analyzer.analyze_delay_and_angle_spreads_isac()

    assert all(len(values) == 0 for values in spreads.values())


def _analyzer_for_cir(cir: np.ndarray, n_tx: int) -> H5ChannelAnalyzer:
    analyzer = H5ChannelAnalyzer("unused.h5")
    analyzer.cell_params = [SimpleNamespace(cid=0, ant_panel_idx=0)]
    analyzer.antenna_panels = {0: SimpleNamespace(total_ports=n_tx)}
    analyzer.cir_per_cell = {0: cir}
    return analyzer


@pytest.mark.parametrize("layout", [2, 3, 4, 5])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("n_rx,n_tx", [(1, 1), (1, 4), (2, 8), (4, 2), (4, 4)])
def test_prb_svs_preserve_layout_snapshot_limit_and_order(
        layout: int, dtype: type[np.complex64] | type[np.complex128],
        n_rx: int, n_tx: int) -> None:
    """Single-tap diagonal channels have known, frequency-independent SVs."""
    n_sv = min(n_rx, n_tx)
    cir = np.zeros((103, 24, n_rx, n_tx), dtype=dtype)
    amplitudes = np.arange(2, 105, dtype=float)
    amplitudes[3] = 0  # Zero-power bins are omitted, without moving other UEs.
    amplitudes[100:] = 1e6  # These UEs must not enter the first-100 sample.
    for index in range(n_sv):
        cir[:, 0, index, index] = amplitudes / 2**index
    if layout in (2, 3):
        data = cir.reshape(103, -1)
    else:
        data = cir.transpose(0, 2, 3, 1)
    if layout in (3, 5):
        data = np.stack([data, data * 100], axis=1)
    result = _analyzer_for_cir(data, n_tx).compute_prb_singular_values(16)
    # sqrt(16)=4; all bins have the same diagonal channel for a given UE.
    largest = np.repeat(amplitudes[:100][amplitudes[:100] > 0] / 4, 16)
    np.testing.assert_allclose(result["largest"], largest, rtol=2e-12, atol=0)
    if n_sv == 1:
        for key in ("smallest", "ratios", "all_normalized"):
            assert result[key].size == 0
    else:
        np.testing.assert_allclose(result["smallest"], largest / 2**(n_sv-1))
        np.testing.assert_allclose(result["ratios"], 2**(n_sv-1))
        expected = np.tile(1 / 2.0**np.arange(1, n_sv), largest.size)
        np.testing.assert_allclose(result["all_normalized"], expected)


def test_prb_svs_cross_fft_batch_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
    """A 2x8 FFT at 2048 takes 0.5 MiB per UE: 70 UEs require two batches."""
    cir = np.zeros((70, 2, 8, 24), dtype=np.complex128)
    cir[:, 0, 0, 0] = np.arange(2, 72)
    cir[:, 1, 1, 0] = np.arange(2, 72) / 2
    original_svd = np.linalg.svd
    calls = []

    def record_svd(
            matrix: np.ndarray, *args: Any, **kwargs: Any
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray]:
        calls.append(matrix.shape)
        return original_svd(matrix, *args, **kwargs)

    monkeypatch.setattr(np.linalg, "svd", record_svd)
    result = _analyzer_for_cir(cir, 8).compute_prb_singular_values()
    assert calls == [(64, 2048, 2, 8), (6, 2048, 2, 8)]
    expected = np.repeat(np.arange(2, 72) / np.sqrt(2048), 2048)
    np.testing.assert_allclose(result["largest"], expected)
    np.testing.assert_allclose(result["all_normalized"], 0.5)


@pytest.mark.parametrize("kind", ["zero", "rank_one", "empty_ue", "empty_rx"])
def test_prb_svs_empty_and_rank_deficient_channels(kind: str) -> None:
    cir = np.zeros((2, 2, 2, 24), dtype=np.complex128)
    if kind == "rank_one":
        cir[:, 0, 0, 0] = 8
    elif kind == "empty_ue":
        cir = cir[:0]
    elif kind == "empty_rx":
        cir = cir[:, :0]
    result = _analyzer_for_cir(cir, 2).compute_prb_singular_values(16)
    if kind != "rank_one":
        assert result == {}
    else:
        np.testing.assert_array_equal(result["largest"], np.full(32, 2.0))
        np.testing.assert_array_equal(result["smallest"], np.zeros(32))
        np.testing.assert_array_equal(result["all_normalized"], np.zeros(32))
        np.testing.assert_array_equal(result["ratios"], np.full(32, 2e12))


def test_prb_svs_retry_failed_batch_without_dropping_neighbor_bins(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """A two-tap channel has one rejected bin between valid FFT bins."""
    cir = np.zeros((1, 2, 2, 24), dtype=np.complex128)
    cir[0, 0, 0, :2] = [4, 1]
    cir[0, 1, 1, 0] = 2
    original_svd = np.linalg.svd

    def fail_one_bin(
            matrix: np.ndarray, *args: Any, **kwargs: Any
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray]:
        if matrix.ndim > 2 or matrix[0, 0] == 2.5:
            raise np.linalg.LinAlgError("injected nonconvergent bin")
        return original_svd(matrix, *args, **kwargs)

    monkeypatch.setattr(np.linalg, "svd", fail_one_bin)
    result = _analyzer_for_cir(cir, 2).compute_prb_singular_values(4)
    largest = np.array([1.5, np.sqrt(4.25), np.sqrt(4.25)])
    np.testing.assert_allclose(result["largest"], largest)
    np.testing.assert_allclose(result["smallest"], np.ones(3))
    np.testing.assert_allclose(result["ratios"], largest)
    np.testing.assert_allclose(result["all_normalized"], 1/largest)


@pytest.mark.parametrize("fft_size", [1, 2048])
def test_prb_svs_cutoff_selection_matches_legacy_svd(fft_size: int) -> None:
    """Rounding at 1e-12 must not swap UE samples in normalized-SV output."""
    rng = np.random.default_rng(6466)
    matrices = rng.normal(size=(100, 2, 8)) + 1j*rng.normal(size=(100, 2, 8))
    matrices *= 1e-12 / np.linalg.svd(matrices, compute_uv=False)[:, 0, None, None]
    cir = np.zeros((100, 2, 8, 24), dtype=np.complex128)
    cir[:, :, :, 0] = matrices * np.sqrt(fft_size)
    # Preserve the original per-matrix, vectors-enabled LAPACK oracle. With
    # tap zero alone, each UE's FFT bins equal this matrix / sqrt(FFT size).
    legacy = np.array([
        np.linalg.svd(matrix / np.sqrt(fft_size), full_matrices=False)[1]
        for matrix in cir[:, :, :, 0]
    ])
    legacy = legacy[legacy[:, 0] > 1e-12]
    result = _analyzer_for_cir(cir, 8).compute_prb_singular_values(fft_size)
    expected = {
        "largest": np.repeat(legacy[:, 0], fft_size),
        "smallest": np.repeat(legacy[:, -1], fft_size),
        "ratios": np.repeat(legacy[:, 0] / np.maximum(legacy[:, -1], 1e-12), fft_size),
        "all_normalized": np.repeat(legacy[:, 1] / legacy[:, 0], fft_size),
    }
    for key, values in expected.items():
        np.testing.assert_array_equal(result[key], values, err_msg=key)


def test_prb_svs_smallest_cutoff_uses_legacy_value(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise the ratio denominator's cutoff independently of selection."""
    cir = np.zeros((1, 2, 2, 24), dtype=np.complex128)
    cir[0, 0, 0, 0], cir[0, 1, 1, 0] = 2, 1e-12
    original_svd = np.linalg.svd

    def round_values_only(
            matrix: np.ndarray, *args: Any, **kwargs: Any
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray]:
        result = original_svd(matrix, *args, **kwargs)
        if kwargs.get("compute_uv", True) is False:
            result[..., -1] = np.nextafter(1e-12, np.inf)
        return result

    monkeypatch.setattr(np.linalg, "svd", round_values_only)
    result = _analyzer_for_cir(cir, 2).compute_prb_singular_values(1)
    np.testing.assert_array_equal(result["smallest"], [1e-12])
    np.testing.assert_array_equal(result["ratios"], [2e12])


def test_prb_svs_failed_legacy_boundary_retry_skips_only_that_matrix(
        monkeypatch: pytest.MonkeyPatch) -> None:
    cir = np.zeros((2, 2, 2, 24), dtype=np.complex128)
    cir[:, 0, 0, 0] = [1e-12, 8]
    cir[:, 1, 1, 0] = [5e-13, 4]
    original_svd = np.linalg.svd

    def fail_legacy_boundary(
            matrix: np.ndarray, *args: Any, **kwargs: Any
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray]:
        if kwargs.get("compute_uv", True) and np.max(np.abs(matrix)) < 1e-10:
            raise np.linalg.LinAlgError("injected legacy boundary failure")
        result = original_svd(matrix, *args, **kwargs)
        if kwargs.get("compute_uv", True) is False:
            result[..., 0, 0, 0] = np.nextafter(1e-12, np.inf)
        return result

    monkeypatch.setattr(np.linalg, "svd", fail_legacy_boundary)
    result = _analyzer_for_cir(cir, 2).compute_prb_singular_values(1)
    np.testing.assert_array_equal(result["largest"], [8])
    np.testing.assert_array_equal(result["all_normalized"], [0.5])


@pytest.mark.parametrize("is_zenith", [False, True])
@pytest.mark.parametrize("angles,powers,expected", [
    ([], None, 0), ([10], None, 0),
    ([179, -179], None, 1),
    ([10, 30], [1, 3], np.sqrt(75)),
    ([10, 30], [0, 0], 10),
    ([float("nan"), 10], None, float("inf")),
])
def test_circular_angle_spread_wrapping_weights_and_invalid_candidates(
        angles: list[float], powers: list[float] | None,
        expected: float, is_zenith: bool) -> None:
    result = H5ChannelAnalyzer("unused.h5").compute_circular_angle_spread(
        angles, powers, is_zenith)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize("layout", [2, 3, 4, 5])
@pytest.mark.parametrize("explicit", [False, True])
def test_serving_cell_lookup_duplicates_ties_and_mutated_inputs(
        layout: int, explicit: bool) -> None:
    analyzer = H5ChannelAnalyzer("unused.h5")
    analyzer.active_link_params = [
        ActiveLinkParams(cid=c, uid=u, link_idx=i, lsp_read_idx=0)
        for i, (c, u) in enumerate([(6, 7), (6, 2), (6, 7), (3, 2), (3, 7)])
    ]
    analyzer.cir_per_cell = {
        c: np.array(values, dtype=complex).reshape((-1,) + (1,)*(layout-1))
        for c, values in [(6, [1, 3, 9]), (3, [3, 1])]
    }
    if explicit:
        # Missing UE 2 still uses fallback; UE 7 overrides the first duplicate.
        analyzer.ue_row_mappings = {6: {7: 2}}
    result = analyzer.get_serving_cell_assignments()
    assert list(result) == [2, 7]
    assert result[2]["cell_id"] == 6  # Equal powers: retain first cell.
    assert result[2]["power_per_cell"] == {6: 9, 3: 9}
    assert result[7]["power_per_cell"] == {6: 81 if explicit else 1, 3: 1}
    # A new call must rebuild indexes even when old CIR/mapping data remains.
    analyzer.active_link_params = [link for link in analyzer.active_link_params if link.cid == 3]
    changed = analyzer.get_serving_cell_assignments()
    assert changed[2]["cell_id"] == changed[7]["cell_id"] == 3
    assert changed[2]["power_per_cell"] == {6: 0, 3: 9}
    assert changed[7]["power_per_cell"] == {6: 0, 3: 1}


def _write_native_isac_powers(h5_path: Path, component: str, single_bs: bool = False) -> str:
    """Write two sensing groups with independently chosen 2x4 port powers."""
    group_name = "isacBackgroundLinks" if component == "background" else "isacTargetLinks"
    group_path = f"topology/{group_name}"
    with h5py.File(h5_path, "a") as h5_file:
        group = h5_file.require_group(group_path)
        # The group sums are 16e-8 and 32e-8. Eight port pairs give 2e-8 and 4e-8.
        powers = np.array([2, 4, 10, 8, 8, 16], dtype=float) * 1e-8
        ids = np.repeat([7, 3], 3)
        if single_bs:
            powers, ids = powers[:3], np.zeros(3, dtype=np.int32)
        group.create_dataset("cir_n_rx_ant", data=np.uint32(2))
        group.create_dataset("cir_n_tx_ant", data=np.uint32(4))
        if component == "background":
            group.create_dataset("scalar_ray_power_sum_antennas", data=powers)
            group.create_dataset("bs_id", data=ids)
            group.create_dataset("rp_id", data=np.resize([2, 0, 1], powers.size))
            # These diagnostics have a different convention and must never replace it.
            group.create_dataset("ray_power_sum_antennas", data=powers * 100)
        else:
            group.create_dataset("ray_power_sum_antennas", data=powers)
            group.create_dataset("tx_id", data=ids)
            group.create_dataset("rx_id", data=ids)
        group.create_dataset("cir_power_sum_antennas", data=powers * 1000)
    return group_path


def _native_isac_analyzer(h5_path: Path, component: str | None) -> H5ChannelAnalyzer:
    """Select the real Phase-2 native-power consumer without comm fallbacks."""
    analyzer = H5ChannelAnalyzer(str(h5_path), calibration_phase=2,
                                 isac_channel_type=component)
    analyzer.isac_config = ISACConfig(isac_type=1, n_st=1)
    return analyzer


@pytest.mark.parametrize("component", ["background", "target"])
def test_native_isac_power_sums_and_port_normalization(
        tmp_path: Path, component: str) -> None:
    """Sum all three RPs or target links by pair, then average eight port pairs once."""
    h5_path = tmp_path / "native_powers.h5"
    _write_native_isac_powers(h5_path, component)
    result = _native_isac_analyzer(h5_path, component)._compute_phase2_coupling_loss_from_cir()
    # Groups are returned in ID order: group 3 has sum 32e-8, group 7 has 16e-8.
    np.testing.assert_allclose(result, 10 * np.log10([4e-8, 2e-8]), rtol=0, atol=1e-12)


@pytest.mark.parametrize("component", ["background", "target"])
@pytest.mark.parametrize("missing", ["power", "cir_n_rx_ant", "cir_n_tx_ant", "first_id", "second_id"])
def test_native_isac_power_requires_exported_metrics(
        tmp_path: Path, component: str, missing: str) -> None:
    """Missing native data is an error even when coherent-power diagnostics exist."""
    h5_path = tmp_path / "missing_power.h5"
    group_path = _write_native_isac_powers(h5_path, component)
    names = ({"power": "scalar_ray_power_sum_antennas", "first_id": "bs_id", "second_id": "rp_id"}
             if component == "background" else
             {"power": "ray_power_sum_antennas", "first_id": "tx_id", "second_id": "rx_id"})
    with h5py.File(h5_path, "a") as h5_file:
        del h5_file[f"{group_path}/{names.get(missing, missing)}"]
    with pytest.raises(ValueError, match="Regenerate the H5 file"):
        _native_isac_analyzer(h5_path, component)._compute_phase2_coupling_loss_from_cir()


@pytest.mark.parametrize("component", ["background", "target"])
@pytest.mark.parametrize("dataset,value", [
    ("power", [-1, 1, 1, 1, 1, 1]),
    ("power", [np.nan, 1, 1, 1, 1, 1]),
    ("power", [np.inf, 1, 1, 1, 1, 1]),
    ("power", [0, 0, 0, 0, 0, 0]),
    ("power", [[1, 1, 1, 1, 1, 1]]),
    ("power", []),
    ("cir_n_rx_ant", 0),
    ("cir_n_tx_ant", -1),
    ("cir_n_tx_ant", 4.0),
    ("cir_n_rx_ant", [2]),
    ("first_id", [7, 7, 7, 3, 3]),
    ("first_id", [-1, 7, 7, 3, 3, 3]),
    ("first_id", [7.0, 7, 7, 3, 3, 3]),
])
def test_native_isac_power_rejects_malformed_data(
        tmp_path: Path, component: str, dataset: str, value: Any) -> None:
    """Reject invalid powers, shapes, IDs and antenna counts before reduction."""
    h5_path = tmp_path / "malformed_power.h5"
    group_path = _write_native_isac_powers(h5_path, component)
    names = ({"power": "scalar_ray_power_sum_antennas", "first_id": "bs_id"}
             if component == "background" else
             {"power": "ray_power_sum_antennas", "first_id": "tx_id"})
    with h5py.File(h5_path, "a") as h5_file:
        group = h5_file[group_path]
        name = names.get(dataset, dataset)
        del group[name]
        group.create_dataset(name, data=value)
    with pytest.raises(ValueError):
        _native_isac_analyzer(h5_path, component)._compute_phase2_coupling_loss_from_cir()


@pytest.mark.parametrize("rp_ids", [[0, 0, 2, 0, 1, 2], [0, 1, 3, 0, 1, 2],
                                    [0, 1, -1, 0, 1, 2], [0, 1, 2],
                                    [0.0, 1, 2, 0, 1, 2]])
def test_native_background_power_requires_three_distinct_rps(
        tmp_path: Path, rp_ids: list[int | float]) -> None:
    """Every BS needs exactly one integer RP ID in each of {0, 1, 2}."""
    h5_path = tmp_path / "bad_rps.h5"
    group_path = _write_native_isac_powers(h5_path, "background")
    with h5py.File(h5_path, "a") as h5_file:
        group = h5_file[group_path]
        del group["rp_id"]
        group.create_dataset("rp_id", data=rp_ids)
    with pytest.raises(ValueError, match="RP records|rp_id"):
        _native_isac_analyzer(h5_path, "background")._compute_phase2_coupling_loss_from_cir()


@pytest.mark.parametrize("calibration_phase", [1, 2])
@pytest.mark.parametrize("component,n_st,disable_background,disable_target", [
    ("background", 1, 1, 0), ("target", 1, 0, 1), ("target", 0, 0, 0),
    (None, 1, 1, 1), (None, 0, 1, 0),
])
def test_disabled_isac_components_have_no_samples(
        tmp_path: Path, component: str | None, n_st: int,
        disable_background: int, disable_target: int, calibration_phase: int) -> None:
    """Disabled or absent components return empty data without opening an H5 file."""
    analyzer = _native_isac_analyzer(tmp_path / "absent.h5", component)
    analyzer.calibration_phase = calibration_phase
    analyzer.isac_config = ISACConfig(
        isac_type=1, n_st=n_st, isac_disable_background=disable_background,
        isac_disable_target=disable_target)
    assert analyzer.compute_coupling_loss_serving_cells_only().size == 0


@pytest.mark.parametrize("isac_type,n_st,disable_background,disable_target,expected", [
    (0, 1, 0, 0, (False, False, False)),
    (1, 0, 0, 0, (False, True, False)),
    (1, 1, 0, 0, (False, False, True)),
    (1, 1, 1, 0, (True, False, False)),
    (1, 1, 0, 1, (False, True, False)),
    (1, 0, 1, 0, (False, False, False)),
    (1, 1, 1, 1, (False, False, False)),
])
def test_isac_modes_follow_effective_component_availability(
        isac_type: int, n_st: int, disable_background: int,
        disable_target: int, expected: tuple[bool, bool, bool]) -> None:
    """An enabled target component requires targets as well as its enable flag."""
    config = ISACConfig(
        isac_type=isac_type, n_st=n_st, isac_disable_background=disable_background,
        isac_disable_target=disable_target)
    assert (config.is_target_only, config.is_background_only, config.is_combined) == expected


def _write_isac_cli_config(h5_path: Path, n_st: int) -> None:
    """Write parser configuration for a real CLI invocation with native RP metrics."""
    system = {field.name: 0 for field in fields(SystemLevelConfig)}
    system.update(isd=500.0, n_site=1, n_sector_per_site=1, n_ut=0,
                  force_los_prob=[0.0, 0.0], force_ut_speed=[0.0, 0.0],
                  isac_type=1, n_st=n_st)
    sim = {field.name: 0 for field in fields(SimConfig)}
    sim.update(center_freq_hz=6e9, bandwidth_hz=5e6, sc_spacing_hz=30e3,
               fft_size=256, n_prb=12, n_prbg=6, n_snapshot_per_slot=1,
               run_mode=1, internal_memory_mode=2, sc_sampling=1)
    with h5py.File(h5_path, "a") as h5_file:
        for name, values in (("systemLevelConfig", system), ("simConfig", sim)):
            record = np.zeros(1, dtype=[
                (key, np.float64, (2,)) if isinstance(value, list) else
                (key, np.float64 if isinstance(value, float) else np.int32)
                for key, value in values.items()])
            for key, value in values.items():
                record[key] = value
            h5_file.create_dataset(name, data=record)


@pytest.mark.parametrize("explicit_background", [False, True])
def test_zero_target_background_reference_calibration_cli(
        tmp_path: Path, explicit_background: bool) -> None:
    """Execute the real CLI through reference lookup and plots, with no method mocks."""
    h5_path = tmp_path / "background.h5"
    _write_isac_calibration_paths(
        h5_path, "isacBackgroundLinks", np.repeat([0, 1, 2], 2),
        np.tile([0.0, 10.0], 3))
    _write_native_isac_powers(h5_path, "background", single_bs=True)
    _write_isac_cli_config(h5_path, n_st=0)
    output = tmp_path / "plots"
    command = [sys.executable, str(CHANNEL_UTIL_DIR / "analysis_channel_stats.py"),
               str(h5_path), "--calibration-phase", "2", "--reference-json",
               str(CHANNEL_UTIL_DIR / "3gpp_calibration_isac_uav_phase2.json"),
               "--output-dir", str(output)]
    if explicit_background:
        command += ["--isac-channel", "background"]
    result = subprocess.run(command, cwd=tmp_path, env={**os.environ, "MPLBACKEND": "Agg"},
                            capture_output=True, text=True, timeout=60, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "ISAC scenario key: TRPmo(b)-6GHz" in result.stdout
    assert (output / "cdf_coupling_loss_rsrp.png").is_file()
    assert (output / "cdf_ds_isac_background.png").is_file()


def test_combined_isac_reference_calibration_cli_still_rejects(
        tmp_path: Path) -> None:
    """A run containing both target and background still needs separate calibration."""
    h5_path = tmp_path / "combined.h5"
    _write_native_isac_powers(h5_path, "background", single_bs=True)
    _write_isac_cli_config(h5_path, n_st=1)
    command = [sys.executable, str(CHANNEL_UTIL_DIR / "analysis_channel_stats.py"),
               str(h5_path), "--calibration-phase", "2", "--reference-json",
               str(CHANNEL_UTIL_DIR / "3gpp_calibration_isac_uav_phase2.json"),
               "--isac-channel", "background", "--output-dir", str(tmp_path / "plots")]
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True,
                            timeout=60, check=False)
    assert result.returncode != 0
    assert "ISAC combined mode not supported" in result.stderr


def _write_phase1_isac_coupling_losses(h5_path: Path) -> None:
    """Keep background values distinct from a target-channel distractor."""
    with h5py.File(h5_path, "a") as h5_file:
        h5_file.create_dataset("topology/isacBackgroundLinks/coupling_loss_db",
                               data=[-80.0, -90.0, -100.0])
        h5_file.create_dataset("topology/isacTargetLinks/coupling_loss_db", data=[-20.0])


@pytest.mark.parametrize("component,n_st,disable_background,disable_target,expected", [
    (None, 0, 0, 0, [-80.0, -90.0, -100.0]),
    (None, 1, 0, 1, [-80.0, -90.0, -100.0]),
    (None, 1, 1, 0, [-20.0]),
    ("background", 1, 0, 0, [-80.0, -90.0, -100.0]),
    ("target", 1, 0, 0, [-20.0]),
])
def test_phase1_isac_uses_effective_component_without_mutating_selection(
        tmp_path: Path, component: str | None, n_st: int,
        disable_background: int, disable_target: int, expected: list[float]) -> None:
    """Read the selected native Phase-1 values, without switching components or fallback."""
    h5_path = tmp_path / "phase1.h5"
    _write_phase1_isac_coupling_losses(h5_path)
    analyzer = _native_isac_analyzer(h5_path, component)
    analyzer.calibration_phase = 1
    analyzer.isac_config = ISACConfig(
        isac_type=1, n_st=n_st, isac_disable_background=disable_background,
        isac_disable_target=disable_target)
    np.testing.assert_array_equal(analyzer.compute_coupling_loss_serving_cells_only(), expected)
    assert analyzer.isac_channel_type == component


@pytest.mark.parametrize("explicit_background", [False, True])
def test_zero_target_phase1_background_cli_without_reference(
        tmp_path: Path, explicit_background: bool) -> None:
    """The real no-reference CLI must plot background values with mean -90 dB."""
    h5_path = tmp_path / "phase1.h5"
    _write_phase1_isac_coupling_losses(h5_path)
    _write_isac_cli_config(h5_path, n_st=0)
    output = tmp_path / "phase1_plots"
    command = [sys.executable, str(CHANNEL_UTIL_DIR / "analysis_channel_stats.py"),
               str(h5_path), "--calibration-phase", "1", "--output-dir", str(output)]
    if explicit_background:
        command += ["--isac-channel", "background"]
    result = subprocess.run(command, cwd=tmp_path, env={**os.environ, "MPLBACKEND": "Agg"},
                            capture_output=True, text=True, timeout=60, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Coupling Loss (Serving Cells): Mean = -90.00 dB" in result.stdout
    assert (output / "cdf_coupling_loss_rsrp.png").is_file()
