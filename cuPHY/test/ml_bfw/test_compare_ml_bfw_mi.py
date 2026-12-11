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

"""Analytic MI and HDF5 consumer regressions; no CUDA runtime is invoked."""

from __future__ import annotations

import json
import os
import runpy
import subprocess
import sys
import tempfile
import unittest
from collections.abc import Iterable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import h5py
import numpy as np
from numpy.typing import ArrayLike, NDArray

MI = SimpleNamespace(
    **runpy.run_path(str(Path(__file__).with_name("compare_ml_bfw_mi.py")))
)


def compound(values: ArrayLike) -> NDArray[np.void]:
    values = np.asarray(values)
    output = np.empty(values.shape, dtype=[("re", "<f4"), ("im", "<f4")])
    output["re"], output["im"] = values.real, values.imag
    return output


def packed(
    values: Iterable[complex], exponent: int = 0, beam_ids: bool = False
) -> NDArray[np.uint8]:
    """Independent scalar 9-bit encoder for exact byte/sign tests."""
    bits = "".join(
        f"{int(component) & 511:09b}"
        for value in values
        for component in (value.real, value.imag)
    )
    header = bytes([exponent]) + (bytes([0x12, 0x34]) if beam_ids else b"")
    return np.frombuffer(
        header + int(bits, 2).to_bytes(len(bits) // 8, "big"), dtype=np.uint8
    )


class MiMathTests(unittest.TestCase):
    def test_one_sided_gate_includes_the_one_percent_boundary(self) -> None:
        self.assertEqual(MI.relative_mi_loss(100, 99), 1)
        self.assertGreater(MI.relative_mi_loss(100, 98.999), 1)
        self.assertLess(MI.relative_mi_loss(100, 101), 0)
        for reference, candidate in ((0, 1), (1, np.nan), (1, -1)):
            with self.assertRaises(ValueError):
                MI.relative_mi_loss(reference, candidate)

    def test_joint_rank_two_differs_from_independent_stream_decoding(self) -> None:
        h = np.zeros((1, 4, 2), dtype=np.complex128)
        h[0, :2] = [[2, 1j], [1, 3]]
        v = np.zeros_like(h)
        v[0, :2] = np.eye(2)
        v /= np.sqrt(2)
        a = h[0].T @ (v[0] / np.sqrt(np.sum(abs(v[0]) ** 2) + 1e-10))
        expected = np.linalg.slogdet(np.eye(2) + a @ a.conj().T)[1] / np.log(2)
        actual = MI.mimo_mi(h, v, np.array([7, 7]))
        self.assertAlmostEqual(actual[0, 0], expected, places=12)

    def test_other_ues_are_interference_and_transpose_is_not_conjugated(self) -> None:
        h = np.array([[[1 + 2j, 3j], [2, 1 - 1j]]])
        v = np.array([[[1, 1j], [0.5j, 1]]])
        a = h[0].T @ (v[0] / np.sqrt(np.sum(abs(v[0]) ** 2) + 1e-10))
        expected = [
            np.log2(1 + abs(a[u, u]) ** 2 / (1 + abs(a[u, 1 - u]) ** 2)) for u in (0, 1)
        ]
        actual = MI.mimo_mi(h, v, np.array([9, 2]))
        np.testing.assert_allclose(actual[0], expected, rtol=1e-12)
        self.assertFalse(np.allclose(actual, MI.mimo_mi(h.conj(), v, np.array([9, 2]))))

    def test_mixed_noncontiguous_layer_order_and_ranks_one_through_four(self) -> None:
        rng = np.random.default_rng(42)
        users = np.array([3, 5, 3, 6, 5, 6, 6, 8, 8, 8, 8, 9])
        h = rng.normal(size=(3, 16, len(users))) + 1j * rng.normal(
            size=(3, 16, len(users))
        )
        v = rng.normal(size=h.shape) + 1j * rng.normal(size=h.shape)
        result = MI.mimo_mi(h, v, users)
        order = np.argsort(users, kind="stable")
        np.testing.assert_allclose(
            result, MI.mimo_mi(h[:, :, order], v[:, :, order], users[order]), rtol=1e-12
        )

    def test_unit_total_power_normalization(self) -> None:
        rng = np.random.default_rng(2)
        h = rng.normal(size=(4, 4, 2)) + 1j * rng.normal(size=(4, 4, 2))
        v = rng.normal(size=h.shape) + 1j * rng.normal(size=h.shape)
        np.testing.assert_allclose(
            MI.mimo_mi(h, v, np.array([0, 1])),
            MI.mimo_mi(h, 100 * v, np.array([0, 1])),
            rtol=1e-9,
        )

    def test_invalid_inputs_are_errors(self) -> None:
        for values in (np.zeros((1, 4, 2)), np.full((1, 4, 2), np.nan)):
            with self.subTest(values=values), self.assertRaises(ValueError):
                MI.mimo_mi(np.ones((1, 4, 2)), values, np.array([0, 1]))
        with self.assertRaises(ValueError):
            MI.mimo_mi(np.ones((1, 4, 5)), np.ones((1, 4, 5)), np.zeros(5))

    def test_bfp9_signs_exponents_antenna_order_and_optional_beam_ids(self) -> None:
        values = np.array([255 - 256j, -1 + 1j, -256 + 255j, 0j])
        for beam_ids in (False, True):
            data = packed(values, exponent=3, beam_ids=beam_ids)[None, None, :]
            decoded = MI.decompress_bfp9(data, 4, 8)
            np.testing.assert_array_equal(decoded[0, :, 0], values)

    def test_malformed_bfp_is_rejected(self) -> None:
        for data, beta in (
            (np.zeros((1, 1, 9), dtype=np.uint8), 1),
            (packed([1j] * 4)[None, None, :], 0),
            (packed([1j] * 4, exponent=32)[None, None, :], 1),
        ):
            with self.subTest(beta=beta), self.assertRaises(ValueError):
                MI.decompress_bfp9(data, 4, beta)

    def test_compressed_single_layer_axis_is_restored(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with h5py.File(Path(directory) / "reference.h5", "w") as file:
                encoded = packed([128, 0, 0, 0])[None, :]
                file["reference"] = np.repeat(encoded, 3, axis=0)
                actual = MI.read_bfp9(file, "reference", 1, 3, 4, 128)
                self.assertEqual(actual.shape, (3, 4, 1))
                np.testing.assert_array_equal(actual[:, 0, 0], np.ones(3))


def make_pair(root: Path, groups: int = 1) -> tuple[Path, Path]:
    directory = root / "GPU_test_input"
    directory.mkdir()
    tv_path = directory / "TVnr_9890_BFW_gNB_CUPHY_s0.h5"
    native_path = root / "bfwDebug_stream.h5"
    (root / "generation.json").write_text(
        json.dumps(
            {
                "base_case_id": 9890,
                "beamformer": "ml.bf.m3.adapter.EstimatorModel.estimate",
            }
        )
    )
    fields = [
        "startPrb",
        "nPrbGrp",
        "nRxAnt",
        "nBfLayers",
        "coefBufIdx",
        "bfLayerPrmStartIdx",
        "bfwPrbGrpSize",
    ]
    table = np.zeros(groups, dtype=[(name, "<u2") for name in fields])
    for index in range(groups):
        table[index] = (0, 3, 4, 2, index, index * 2, 2)
    layers = np.array(
        [(0, 0), (1, 0)] * groups,
        dtype=[("chEstInfoBufIdx", "<u2"), ("ueLayerIndex", "u1")],
    )
    with h5py.File(tv_path, "w") as tv, h5py.File(native_path, "w") as native:
        tv["sizes"] = np.array(
            [(groups, 2)], dtype=[("nUeGrps", "<u2"), ("srsPrbGrpSize", "<u2")]
        )
        tv["cuphyBfwUeGrpPrm"], tv["cuphyBfwLayerPrm"] = table, layers
        tv["bfwStatParms"] = np.array([(128,)], dtype=[("beta", "<f4")])
        for name in fields[:5]:
            native[name] = table[name]
        for column in range(2):
            native[f"chEstInfoBufIdx{column}"] = np.full(groups, column)
            native[f"ueLayerIndex{column}"] = np.zeros(groups)
        for name, value in (
            ("chEstBuf_startPrbGrps", [0, 0]),
            ("startValidPrg", [0, 0]),
            ("nValidPrg", [3, 3]),
        ):
            tv[name] = value
        native["chEstBuffsStartPrbGrps"] = [0, 0]
        for ue in range(2):
            channel = np.zeros((1, 4, 3), dtype=np.complex128)
            channel[0, ue, :] = 2 + np.arange(3)
            tv[f"chEstBufHalf{ue}"] = compound(channel)
            native[f"chEstBuff{ue}"] = compound(channel)
        v = np.zeros((3, 2, 4), dtype=np.complex128)
        v[:, 0, 0], v[:, 1, 1] = 1, 1
        encoded = np.stack([packed([128, 0, 0, 0]), packed([0, 128, 0, 0])])[:, None, :]
        for index in range(groups):
            # Existing references are deliberately different; MI must read
            # the explicit uncompressed ML reference for a MU group.
            tv[f"bfwBuf{index}"] = compound(v[:, ::-1, :])
            tv[f"bfwCompBuf{index}"] = np.repeat(encoded[::-1], 3, axis=1)
            tv[f"bfwMlUeGrp{index}"] = compound(v)
            native[f"bfwComp{index}"] = np.repeat(encoded, 3, axis=1)
    return tv_path, native_path


class TvConsumerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.tv, self.native = make_pair(self.root, groups=2)
        self.report = self.root / "report.json"

    def run_comparison(self) -> int:
        return MI.main(
            [
                "--reference-tv",
                str(self.tv),
                "--cuda-output",
                str(self.native),
                "--mode",
                "stream",
                "--report",
                str(self.report),
            ]
        )

    def test_identical_outputs_cover_every_prg_and_group(self) -> None:
        self.assertEqual(self.run_comparison(), 0)
        report = json.loads(self.report.read_text())
        self.assertTrue(report["passed"])
        self.assertEqual(len(report["groups"]), 2)
        self.assertEqual(report["groups"][0]["prgs"], 3)
        self.assertEqual(np.shape(report["groups"][0]["cuda_mi_per_prg_ue"]), (3, 2))
        expected = np.log2(1 + np.arange(2, 5) ** 2 / (2 + 1e-10))
        np.testing.assert_allclose(
            report["groups"][0]["cuda_mi_per_prg_ue"],
            np.repeat(expected[:, None], 2, axis=1),
        )
        self.assertAlmostEqual(
            report["groups"][0]["cuda_mean_mi"], float(2 * expected.mean())
        )
        self.assertEqual(report["groups"][0]["coefficient_relative_l2_error"], 0)
        self.assertEqual(len(report["reference_tv"]["sha256"]), 64)

    def test_mi_loss_fails_but_evaluates_later_groups(self) -> None:
        with h5py.File(self.native, "r+") as native:
            native["bfwComp0"][...] = np.flip(native["bfwComp0"][...], axis=0)
        self.assertEqual(self.run_comparison(), 1)
        groups = json.loads(self.report.read_text())["groups"]
        self.assertFalse(groups[0]["passed"])
        self.assertTrue(groups[1]["passed"])
        self.assertGreater(groups[0]["mi_loss_percent"], 1)

    def test_cuda_gain_passes_and_coefficient_error_is_separate(self) -> None:
        with h5py.File(self.tv, "r+") as tv:
            value = MI.read_complex(tv["bfwMlUeGrp0"])
            tv["bfwMlUeGrp0"][...] = compound(0.5 * value + value[:, ::-1, :])
        self.assertEqual(self.run_comparison(), 0)
        group = json.loads(self.report.read_text())["groups"][0]
        self.assertLess(group["mi_loss_percent"], -1)
        self.assertGreater(group["coefficient_relative_l2_error"], 0.09)

    def test_channel_substitution_is_an_execution_error(self) -> None:
        with h5py.File(self.native, "r+") as native:
            native["chEstBuff0"][...] = compound(np.ones((1, 4, 3)))
        self.assertEqual(self.run_comparison(), 2)
        self.assertFalse(json.loads(self.report.read_text())["passed"])

    def test_missing_group_is_an_execution_error(self) -> None:
        with h5py.File(self.native, "r+") as native:
            del native["bfwComp1"]
        self.assertEqual(self.run_comparison(), 2)

    def test_missing_ml_reference_never_falls_back_to_classical_coefficients(
        self,
    ) -> None:
        with h5py.File(self.tv, "r+") as tv:
            tv["bfwBuf0"][...] = tv["bfwMlUeGrp0"][...]
            tv["bfwMlCompUeGrp0"] = tv["bfwCompBuf0"][...]
            del tv["bfwMlUeGrp0"]
        self.assertEqual(self.run_comparison(), 2)
        self.assertIn("bfwMlUeGrp0", json.loads(self.report.read_text())["error"])

    def test_mixed_su_group_uses_classical_reference(self) -> None:
        with h5py.File(self.tv, "r+") as tv, h5py.File(self.native, "r+") as native:
            channel = np.concatenate(
                (tv["chEstBufHalf0"][...], tv["chEstBufHalf1"][...]), axis=0
            )
            del tv["chEstBufHalf0"], native["chEstBuff0"]
            tv["chEstBufHalf0"], native["chEstBuff0"] = channel, channel
            layers = tv["cuphyBfwLayerPrm"][...]
            layers[2], layers[3] = (0, 0), (0, 1)
            tv["cuphyBfwLayerPrm"][...] = layers
            native["chEstInfoBufIdx1"][1], native["ueLayerIndex1"][1] = 0, 1
            tv["bfwBuf1"][...] = tv["bfwMlUeGrp1"][...]
            del tv["bfwMlUeGrp1"]
        self.assertEqual(self.run_comparison(), 0)
        groups = json.loads(self.report.read_text())["groups"]
        self.assertEqual(groups[0]["reference_dataset"], "bfwMlUeGrp0")
        self.assertEqual(groups[1]["reference_dataset"], "bfwBuf1")
        self.assertEqual(groups[1]["reference_kind"], "classical BFW")

    def test_missing_prg_is_an_execution_error(self) -> None:
        with h5py.File(self.native, "r+") as native:
            data = native["bfwComp0"][...]
            del native["bfwComp0"]
            native["bfwComp0"] = data[:, :-1]
        self.assertEqual(self.run_comparison(), 2)

    def test_tv_can_be_compared_without_optional_generation_sidecar(self) -> None:
        (self.root / "generation.json").unlink()
        self.assertEqual(self.run_comparison(), 0)
        self.assertNotIn("generation", json.loads(self.report.read_text()))

    def test_wrong_case_identity_is_an_execution_error(self) -> None:
        (self.root / "generation.json").write_text(
            json.dumps({"base_case_id": 9900, "beamformer": "another.reference"})
        )
        self.assertEqual(self.run_comparison(), 2)

    def test_mismatched_layer_mapping_is_an_execution_error(self) -> None:
        with h5py.File(self.native, "r+") as native:
            native["ueLayerIndex0"][0] = 1
        self.assertEqual(self.run_comparison(), 2)

    def use_full_rank_case(self) -> None:
        root = self.root / "full rank"
        root.mkdir()
        self.tv, self.native = make_pair(root)
        antennas, rank, prgs = 64, 32, 3
        layers = np.array(
            [(column // 2, column % 2) for column in range(rank)],
            dtype=[("chEstInfoBufIdx", "<u2"), ("ueLayerIndex", "u1")],
        )
        with h5py.File(self.tv, "r+") as tv, h5py.File(self.native, "r+") as native:
            groups = tv["cuphyBfwUeGrpPrm"][...]
            groups["nRxAnt"], groups["nBfLayers"] = antennas, rank
            tv["cuphyBfwUeGrpPrm"][...] = groups
            native["nRxAnt"][...], native["nBfLayers"][...] = antennas, rank
            del tv["cuphyBfwLayerPrm"]
            tv["cuphyBfwLayerPrm"] = layers
            for name, values in (
                ("chEstBuf_startPrbGrps", np.zeros(rank // 2)),
                ("startValidPrg", np.zeros(rank // 2)),
                ("nValidPrg", np.full(rank // 2, prgs)),
            ):
                del tv[name]
                tv[name] = values
            del native["chEstBuffsStartPrbGrps"]
            native["chEstBuffsStartPrbGrps"] = np.zeros(rank // 2)
            for ue in range(rank // 2):
                channel = np.zeros((2, antennas, prgs), dtype=np.complex128)
                for layer in range(2):
                    channel[layer, 2 * ue + layer] = 2 + np.arange(prgs)
                for file, name in (
                    (tv, f"chEstBufHalf{ue}"),
                    (native, f"chEstBuff{ue}"),
                ):
                    if name in file:
                        del file[name]
                    file[name] = compound(channel)
            native["ueGrpChEstInfoBufIdx0"] = layers["chEstInfoBufIdx"]
            native["ueGrpChEstUeLayerIdx0"] = layers["ueLayerIndex"]
            weights = np.zeros((prgs, rank, antennas), dtype=np.complex128)
            weights[:, np.arange(rank), np.arange(rank)] = 1
            encoded = np.stack(
                [packed(128 * weights[0, column]) for column in range(rank)]
            )
            for name in ("bfwMlUeGrp0", "bfwBuf0", "bfwCompBuf0"):
                del tv[name]
            tv["bfwMlUeGrp0"], tv["bfwBuf0"] = compound(weights), compound(weights)
            tv["bfwCompBuf0"] = np.repeat(encoded[:, None, :], prgs, axis=1)
            del native["bfwComp0"]
            native["bfwComp0"] = tv["bfwCompBuf0"][...]
            # An older capture has only the first sixteen mapping columns.
            for column in range(16):
                for field in ("chEstInfoBufIdx", "ueLayerIndex"):
                    name = f"{field}{column}"
                    if name in native:
                        del native[name]
                    native[name] = [layers[field][column]]

    def test_full_rank_capture_checks_all_32_layers(self) -> None:
        self.use_full_rank_case()
        self.assertEqual(self.run_comparison(), 0)
        group = json.loads(self.report.read_text())["groups"][0]
        self.assertEqual(group["ranks"], [2] * 16)
        self.assertEqual(group["prgs"], 3)

    def test_mapping_errors_past_column_15_are_execution_errors(self) -> None:
        self.use_full_rank_case()
        for field in ("ueGrpChEstInfoBufIdx0", "ueGrpChEstUeLayerIdx0"):
            with self.subTest(field=field):
                with h5py.File(self.native, "r+") as native:
                    original = native[field][17]
                    native[field][17] = original + 1
                self.assertEqual(self.run_comparison(), 2)
                with h5py.File(self.native, "r+") as native:
                    native[field][17] = original

    def test_full_rank_capture_requires_every_native_mapping(self) -> None:
        self.use_full_rank_case()
        with h5py.File(self.native, "r+") as native:
            del native["ueGrpChEstInfoBufIdx0"], native["ueGrpChEstUeLayerIdx0"]
        self.assertEqual(self.run_comparison(), 2)

    def test_prg_gather_honors_valid_window_and_nonzero_buffer_origin(self) -> None:
        with h5py.File(self.native, "r+") as native, h5py.File(self.tv, "r+") as tv:
            tv["chEstBuf_startPrbGrps"][...] = [5, 5]
            native["chEstBuffsStartPrbGrps"][...] = [5, 5]
            tv["startValidPrg"][...] = [6, 6]
            tv["nValidPrg"][...] = [2, 2]
            group = tv["cuphyBfwUeGrpPrm"][...][0]
            group["startPrb"] = 10
            group["bfwPrbGrpSize"] = 4
            result = MI.group_channel(
                tv, native, group, tv["cuphyBfwLayerPrm"][...][:2], 2
            )
            # Center PRGs 6, 8, 10 clamp to 6, 7, 7; local indices 1, 2, 2.
            np.testing.assert_array_equal(result[:, 0, 0], [3, 4, 4])

    def test_nonfinite_reference_is_an_execution_error(self) -> None:
        with h5py.File(self.tv, "r+") as tv:
            data = tv["bfwMlUeGrp0"][...]
            data["re"][0, 0, 0] = np.nan
            tv["bfwMlUeGrp0"][...] = data
        self.assertEqual(self.run_comparison(), 2)

    def test_reference_mi_uses_uncompressed_values_without_quantization(self) -> None:
        amplitudes = np.array([0.1234567, 0.9876543], dtype=np.float32).astype(
            np.float64
        )
        with h5py.File(self.tv, "r+") as tv:
            value = np.zeros((3, 2, 4), dtype=np.complex128)
            value[:, 0, 0], value[:, 1, 1] = amplitudes
            tv["bfwMlUeGrp0"][...] = compound(value)
            # An optional old compressed reference must not be selected.
            tv["bfwMlCompUeGrp0"] = tv["bfwCompBuf0"][...]
        self.assertEqual(self.run_comparison(), 0)
        normalized_power = amplitudes**2 / (np.sum(amplitudes**2) + 1e-10)
        expected = (
            np.log2(1 + np.arange(2, 5)[:, None] ** 2 * normalized_power).sum(1).mean()
        )
        group = json.loads(self.report.read_text())["groups"][0]
        self.assertEqual(group["reference_dataset"], "bfwMlUeGrp0")
        self.assertAlmostEqual(group["reference_mean_mi"], float(expected), places=11)

    def test_invalid_reference_mean_is_an_execution_error(self) -> None:
        with h5py.File(self.native, "r+") as native, h5py.File(self.tv, "r+") as tv:
            for ue in range(2):
                zeros = compound(np.zeros((1, 4, 3)))
                native[f"chEstBuff{ue}"][...], tv[f"chEstBufHalf{ue}"][...] = (
                    zeros,
                    zeros,
                )
        self.assertEqual(self.run_comparison(), 2)


class UnitTestBlockExitTests(unittest.TestCase):
    """Exercise the real dispatch loop with synthetic test blocks, without a GPU."""

    def run_blocks(
        self, functions: str, *, debug: bool
    ) -> subprocess.CompletedProcess[str]:
        source = (Path(__file__).resolve().parents[1] / "cuphy_unit_test.sh").read_text()
        policy_start = source.index('if [ -z "$DEBUG" ]; then')
        policy_end = source.index("\nfi", policy_start) + len("\nfi")
        dispatch_start = source.index(
            "# Run all test blocks in the (possibly modified) array"
        )
        script = (
            source[policy_start:policy_end]
            + "\nEXITCODE=0\n"
            + functions
            + "\nunit_test_blocks=(block_0 block_1 block_2)\n"
            + source[dispatch_start:]
        )
        environment = {**os.environ}
        environment.pop("DEBUG", None)
        if debug:
            environment["DEBUG"] = "1"
        return subprocess.run(
            ["/bin/bash", "-c", script],
            env=environment,
            capture_output=True,
            text=True,
        )

    def test_first_failure_is_preserved_and_debug_continues(self) -> None:
        for debug in (False, True):
            for statuses in ((0, 0, 0), (1, 0, 0), (0, 3, 0), (7, 3, 0), (0, 0, 9)):
                with self.subTest(debug=debug, statuses=statuses):
                    functions = "\n".join(
                        f"function block_{index} {{ "
                        f"echo BLOCK_{index}:$EXITCODE; return {status}; }}"
                        for index, status in enumerate(statuses)
                    )
                    result = self.run_blocks(functions, debug=debug)
                    first_failure = next(
                        (index for index, status in enumerate(statuses) if status), None
                    )
                    expected = 0 if first_failure is None else statuses[first_failure]
                    self.assertEqual(result.returncode, expected, result.stderr)
                    count = (
                        len(statuses)
                        if debug or first_failure is None
                        else first_failure + 1
                    )
                    self.assertEqual(
                        result.stdout.splitlines(),
                        [f"BLOCK_{index}:0" for index in range(count)],
                    )

    def test_normal_mode_keeps_errexit_inside_test_blocks(self) -> None:
        result = self.run_blocks(
            """
function block_0 { echo FIRST; }
function block_1 { echo FAILING; (exit 7); echo UNREACHABLE; }
function block_2 { echo LATER; }
""",
            debug=False,
        )
        self.assertEqual(result.returncode, 7, result.stderr)
        self.assertEqual(result.stdout.splitlines(), ["FIRST", "FAILING"])


class TvSelectionTests(unittest.TestCase):
    """Run the actual find filters and ordinary test blocks without a GPU."""

    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.vectors = self.root / "input vectors"
        self.vectors.mkdir()
        self.ml_ids = (9890, 9892, 9894, 9896, 9898, 9900, 9902, 9904)
        self.ordinary_ids = (9830, 9891, 9906, 19890)
        for case in self.ml_ids + self.ordinary_ids:
            (self.vectors / f"TVnr_{case}_BFW_gNB_CUPHY_s0.h5").touch()
        (self.vectors / "TVnr_9890_BFW_gNB_CUPHY_s1.h5").touch()
        (self.vectors / "TVnr_0900_SRS_gNB_CUPHY_s0.h5").touch()
        self.examples = self.root / "native examples"
        for directory, binary in (
            ("bfc", "cuphy_ex_bfc"),
            ("srs_bfw", "cuphy_ex_srs_bfw"),
        ):
            target = self.examples / directory / binary
            target.parent.mkdir(parents=True)
            target.touch()
        self.text = (
            Path(__file__).resolve().parents[1] / "cuphy_unit_test.sh"
        ).read_text()
        start = self.text.index("ML_BFW_TV_EXCLUDE=(")
        end = self.text.index("\nfi\n", start) + 3
        self.filter = self.text[start:end]

    def function(self, name: str) -> str:
        start = self.text.index(f"function {name} {{")
        end = self.text.index("\n}\n", start) + 3
        return self.text[start:end]

    def run_block(
        self,
        block: str,
        *,
        streams: str = "1",
        single_file: bool = False,
        mi: str = "1",
    ) -> subprocess.CompletedProcess[str]:
        script = "set -e\n" + self.filter
        for name in ("collect_tvs", "shell_cmd", block):
            script += "\n" + self.function(name)
        script += """
function checkBinFile { :; }
function runtest { printf 'RUN %s\\n' "$1"; }
function get_srs_tv_from_bfw {
    printf 'PROBE %s\\n' "$1" >&2
    printf '900\\n'
}
"""
        script += block + "\n"
        base = (
            self.vectors / "TVnr_9890_BFW_gNB_CUPHY_s0.h5"
            if single_file
            else self.vectors
        )
        return subprocess.run(
            ["/bin/bash", "-c", script],
            cwd=self.root,
            env={
                **os.environ,
                "BASE_TV_PATH": str(base),
                "CUPHY_EXAMPLES": str(self.examples),
                "ENABLE_STREAMS": streams,
                "ENABLE_ML_BFW_MI": mi,
                "RUN_COMPUTE_SANITIZER": "0",
                "DLBF_ML_CONFIG": "",
            },
            capture_output=True,
            text=True,
        )

    def check_only_ordinary_tvs(
        self, result: subprocess.CompletedProcess[str], expected_runs: int
    ) -> None:
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        runs = [line for line in result.stdout.splitlines() if line.startswith("RUN ")]
        self.assertEqual(len(runs), expected_runs, result.stdout)
        for case in self.ml_ids:
            self.assertNotIn(f"TVnr_{case}_BFW", "\n".join(runs) + result.stderr)
        for case in self.ordinary_ids:
            self.assertIn(f"TVnr_{case}_BFW", "\n".join(runs))

    def test_bwc_excludes_all_mlbf_ids_and_keeps_adjacent_ordinary_cases(self) -> None:
        self.check_only_ordinary_tvs(
            self.run_block("runBWC"), 2 * len(self.ordinary_ids)
        )

    def test_bwc_graph_only_keeps_the_same_exclusions(self) -> None:
        self.check_only_ordinary_tvs(
            self.run_block("runBWC", streams="0"), len(self.ordinary_ids)
        )

    def test_srs_bfw_excludes_mlbf_before_probing_srs_dependencies(self) -> None:
        self.check_only_ordinary_tvs(
            self.run_block("runSRSBFW"), len(self.ordinary_ids)
        )

    def test_explicit_mlbf_file_is_excluded_from_both_ordinary_paths(self) -> None:
        for block in ("runBWC", "runSRSBFW"):
            with self.subTest(block=block):
                result = self.run_block(block, single_file=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertNotIn("RUN ", result.stdout)
                self.assertNotIn("PROBE ", result.stderr)

    def test_mi_disabled_keeps_mlbf_tvs_in_ordinary_paths(self) -> None:
        for block in ("runBWC", "runSRSBFW"):
            with self.subTest(block=block):
                result = self.run_block(block, mi="0")
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn("RUN ", result.stdout)
                self.assertIn("TVnr_9890_BFW_gNB_CUPHY", result.stdout)


class UnitTestEntryPointTests(unittest.TestCase):
    """Execute the actual shell block with a fake producer and the real MI gate."""

    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        reference = self.root / "reference data"
        reference.mkdir()
        self.tv, self.native = make_pair(reference, groups=2)
        self.work = self.root / "working directory"
        self.work.mkdir()
        self.build = self.root / "build/cuPHY"
        examples = self.build / "examples/srs_bfw"
        examples.mkdir(parents=True)
        (self.build / "CMakeCache.txt").write_text(
            "ACAR_ENABLE_ML_BFW:BOOL=ON\nACAR_ML_BFW_FULL_RANK:BOOL=ON\n"
        )
        self.config = self.root / "runtime config.yaml"
        self.config.write_text("bfw_module: mlbf\nmodel_lib_path: ./runtime.so\n")
        self.runs = self.root / "native-runs.jsonl"
        self.observed = self.root / "observed reports"
        self.observed.mkdir()
        self.python = self.root / "python-observer"
        self.python.write_text(
            f"#!{sys.executable}\n"
            """
import os, shutil, subprocess, sys
from pathlib import Path

arguments = sys.argv[1:]
result = subprocess.run([os.environ['TEST_PYTHON'], *arguments])
if '--report' in arguments:
    report = Path(arguments[arguments.index('--report') + 1])
    if report.is_file():
        shutil.copyfile(report, Path(os.environ['OBSERVED_REPORTS']) / report.name)
raise SystemExit(result.returncode)
"""
        )
        self.python.chmod(0o755)
        executable = examples / "cuphy_ex_srs_bfw"
        executable.write_text(
            f"#!{sys.executable}\n"
            """
import argparse, json, os, shutil
from pathlib import Path
import h5py
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('--bfw', required=True)
parser.add_argument('--ml-config', required=True)
parser.add_argument('--output')
parser.add_argument('-m', type=int, required=True)
parser.add_argument('-r', type=int, required=True)
args = parser.parse_args()
assert str(Path.cwd()) == os.environ['EXPECTED_WORKING_DIRECTORY']
with open(os.environ['NATIVE_RUNS'], 'a') as log:
    log.write(json.dumps(vars(args)) + '\\n')
if args.output:
    output = Path('bfwDebug_' + args.output)
    shutil.copyfile(os.environ['NATIVE_FIXTURE'], output)
    with h5py.File(output, 'r+') as native:
        if str(args.m) == os.environ.get('MI_FAIL_MODE'):
            native['bfwComp0'][...] = np.flip(native['bfwComp0'][...], axis=0)
        if os.environ.get('INCOMPLETE_OUTPUT'):
            del native['bfwComp1']
print('ML-based BFW initialized: synthetic test producer')
if Path(args.bfw).name == 'TVnr_9904_BFW_gNB_CUPHY_s0.h5':
    print('BFW routing: module=rZF, reason=MLBF_NO_MU_GROUP, groups=2, mu_groups=0, su_groups=2, group=0, active_entries=0, reason_count=1')
if not os.environ.get('OMIT_COEFFICIENT_RESULTS'):
    with h5py.File(os.environ['NATIVE_FIXTURE']) as native:
        for group in range(len(native['nPrbGrp'])):
            print(f'Test PASS: BFW cell[00] ueGrp[{group:02d}]: decompressed BFW coefficents match')
raise SystemExit(int(os.environ.get('NATIVE_STATUS', '0')))
"""
        )
        executable.chmod(0o755)
        source = Path(__file__).resolve().parents[1] / "cuphy_unit_test.sh"
        text = source.read_text()
        functions = []
        for name in ("shell_cmd", "collect_tvs", "runMlBfwPDSCH"):
            subshell = name == "runMlBfwPDSCH"
            signature = f"function {name}() (" if subshell else f"function {name} {{"
            start = text.index(signature)
            end = text.index("\n)\n" if subshell else "\n}\n", start) + 3
            functions.append(text[start:end])
        self.script = (
            "set -e\n"
            + "\n".join(functions)
            + """
function runtest {
    [ "$2" = 0 ] || return 90
    local producer_status=0
    eval "$1" > "$LOGFILE" 2>&1 || producer_status=$?
    if [[ "${INTERRUPT_NATIVE:-}" == 1 ]]; then kill -TERM "$BASHPID"; fi
    return "$producer_status"
}
function checkBinFile { return 99; }
function mv {
    if [[ "${FAIL_MOVE:-}" == 1 ]]; then return 17; fi
    command mv "$@"
}
LOGFILE=unit.log
runMlBfwPDSCH
"""
        )

    def run_block(
        self, *, mi: str | None = "1", **overrides: str
    ) -> subprocess.CompletedProcess[str]:
        environment = {
            **os.environ,
            "BASE_TV_PATH": str(self.tv.parent),
            "BUILD_DIR": str(self.build),
            "CUPHY_EXAMPLES": str(self.build / "examples"),
            "CUPHY_ROOT": str(Path(__file__).resolve().parents[2]),
            "DLBF_ML_CONFIG": str(self.config),
            "PYTHON3": str(self.python),
            "TEST_PYTHON": sys.executable,
            "OBSERVED_REPORTS": str(self.observed),
            "ENABLE_STREAMS": "1",
            "NATIVE_FIXTURE": str(self.native),
            "NATIVE_RUNS": str(self.runs),
            "EXPECTED_WORKING_DIRECTORY": str(self.work),
            **overrides,
        }
        if mi is None:
            environment.pop("ENABLE_ML_BFW_MI", None)
        else:
            environment["ENABLE_ML_BFW_MI"] = mi
        patterns = ("mlbf-mi.*", "bfwDebug_mlbf-mi.*", "srsDebug_mlbf-mi.*")
        before = {path for pattern in patterns for path in self.work.glob(pattern)}
        result = subprocess.run(
            ["/bin/bash", "-c", self.script],
            cwd=self.work,
            env=environment,
            capture_output=True,
            text=True,
        )
        after = {path for pattern in patterns for path in self.work.glob(pattern)}
        self.assertEqual(after, before, result.stdout + result.stderr)
        return result

    def reports(self) -> list[dict[str, Any]]:
        return [
            json.loads(file.read_text())
            for file in sorted(self.observed.glob("*-mi.json"))
        ]

    def test_opted_in_block_scores_both_modes(self) -> None:
        result = self.run_block()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        reports = self.reports()
        self.assertEqual({report["mode"] for report in reports}, {"stream", "graph"})
        self.assertTrue(
            all(report["passed"] and len(report["groups"]) == 2 for report in reports)
        )
        self.assertEqual(len(self.runs.read_text().splitlines()), 2)
        self.assertTrue((self.work / "unit.log").is_file())
        self.assertFalse(list(self.work.glob("bfwDebug_*.h5")))

    def test_default_run_needs_no_mi_capture_or_comparator(self) -> None:
        result = self.run_block(mi=None, PYTHON3="/missing/mi/python")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        calls = [json.loads(line) for line in self.runs.read_text().splitlines()]
        self.assertEqual({call["m"] for call in calls}, {0, 1})
        self.assertTrue(all(call["output"] is None for call in calls))
        self.assertFalse(self.reports())
        self.assertFalse((self.work / "mlbf_mi.log").exists())

    def test_stream_preference_is_retained(self) -> None:
        result = self.run_block(ENABLE_STREAMS="0")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual([report["mode"] for report in self.reports()], ["graph"])

    def test_mi_failure_fails_the_block_and_completes_both_modes(self) -> None:
        result = self.run_block(MI_FAIL_MODE="0")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        reports = {report["mode"]: report for report in self.reports()}
        self.assertFalse(reports["stream"]["passed"])
        self.assertTrue(reports["graph"]["passed"])

    def test_graph_mi_failure_is_not_hidden_by_stream_success(self) -> None:
        result = self.run_block(MI_FAIL_MODE="1")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertEqual(len(self.reports()), 2)

    def test_mi_verdicts_survive_native_log_overwrite_and_capture_cleanup(self) -> None:
        result = self.run_block(MI_FAIL_MODE="0")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        verdicts = (self.work / "mlbf_mi.log").read_text()
        self.assertIn("TVnr_9890_BFW_gNB_CUPHY_s0.h5 (stream)", verdicts)
        self.assertIn("TVnr_9890_BFW_gNB_CUPHY_s0.h5 (graph)", verdicts)
        self.assertIn("result=FAIL", verdicts)
        self.assertIn("result=PASS", verdicts)
        self.assertNotIn("MLBF_MI", (self.work / "unit.log").read_text())

    def test_synthetic_producer_uses_the_selected_python(self) -> None:
        tools = self.root / "alternate tools"
        tools.mkdir()
        python = tools / "python3"
        python.write_text("#!/bin/sh\nexit 97\n")
        python.chmod(0o755)
        result = self.run_block(
            PATH=str(tools) + os.pathsep + os.environ["PATH"],
            PYTHON3=sys.executable,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(len(self.runs.read_text().splitlines()), 2)

    def test_incomplete_output_stops_with_an_execution_error(self) -> None:
        result = self.run_block(INCOMPLETE_OUTPUT="1")
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertEqual(len(self.reports()), 1)
        self.assertIn("error", self.reports()[0])
        self.assertIn("MLBF_MI ERROR:", (self.work / "mlbf_mi.log").read_text())

    def test_native_error_is_propagated_and_captures_are_cleaned(self) -> None:
        result = self.run_block(NATIVE_STATUS="3")
        self.assertEqual(result.returncode, 3, result.stdout + result.stderr)
        self.assertFalse(self.reports())
        self.assertTrue((self.work / "unit.log").is_file())

    def test_move_error_cleans_up_unmoved_capture_and_preserves_status(self) -> None:
        result = self.run_block(FAIL_MOVE="1")
        self.assertEqual(result.returncode, 17, result.stdout + result.stderr)
        self.assertFalse(self.reports())

    def test_handled_interruption_cleans_up_unmoved_capture(self) -> None:
        result = self.run_block(INTERRUPT_NATIVE="1")
        self.assertEqual(result.returncode, 143, result.stdout + result.stderr)
        self.assertFalse(self.reports())

    def test_cleanup_leaves_unrelated_artifacts_untouched(self) -> None:
        directory = self.work / "mlbf-mi.previous-run"
        directory.mkdir()
        sentinel = directory / "saved.txt"
        sentinel.write_text("existing evidence")
        unrelated = self.work / "bfwDebug_mlbf-mi.previous-run.h5"
        unrelated.write_bytes(b"existing capture")
        result = self.run_block(MI_FAIL_MODE="1")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertEqual(sentinel.read_text(), "existing evidence")
        self.assertEqual(unrelated.read_bytes(), b"existing capture")

    def test_cleanup_does_not_replace_the_callers_exit_trap(self) -> None:
        self.script = self.script.replace(
            "LOGFILE=unit.log", "LOGFILE=unit.log\ntrap 'echo CALLER_EXIT' EXIT"
        )
        result = self.run_block()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(result.stdout.count("CALLER_EXIT"), 1)

    def use_mixed_case(self) -> None:
        reference = self.root / "mixed reference"
        reference.mkdir()
        tv, self.native = make_pair(reference, groups=3)
        self.tv = tv.with_name("TVnr_9900_BFW_gNB_CUPHY_s0.h5")
        tv.rename(self.tv)
        with h5py.File(self.tv, "r+") as tv, h5py.File(self.native, "r+") as native:
            channel = np.concatenate(
                (tv["chEstBufHalf0"][...], tv["chEstBufHalf1"][...]), axis=0
            )
            del tv["chEstBufHalf0"], native["chEstBuff0"]
            tv["chEstBufHalf0"], native["chEstBuff0"] = channel, channel
            layers = tv["cuphyBfwLayerPrm"][...]
            for group in (1, 2):
                layers[2 * group], layers[2 * group + 1] = (0, 0), (0, 1)
                native["chEstInfoBufIdx1"][group] = 0
                native["ueLayerIndex1"][group] = 1
                tv[f"bfwBuf{group}"][...] = tv[f"bfwMlUeGrp{group}"][...]
                tv[f"bfwCompBuf{group}"][...] = native[f"bfwComp{group}"][...]
                del tv[f"bfwMlUeGrp{group}"]
            tv["cuphyBfwLayerPrm"][...] = layers
        (reference / "generation.json").write_text(
            json.dumps(
                {
                    "base_case_id": 9900,
                    "beamformer": "ml.bf.m3.adapter.EstimatorModel.estimate",
                }
            )
        )

    def test_mixed_case_scores_all_groups_and_retains_existing_coefficient_checks(
        self,
    ) -> None:
        self.use_mixed_case()
        result = self.run_block()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(len(self.reports()), 2)
        self.assertTrue(all(len(report["groups"]) == 3 for report in self.reports()))
        for report in self.reports():
            self.assertEqual(
                [group["reference_dataset"] for group in report["groups"]],
                ["bfwMlUeGrp0", "bfwBuf1", "bfwBuf2"],
            )

    def test_missing_mixed_su_coefficient_results_still_fail(self) -> None:
        self.use_mixed_case()
        result = self.run_block(OMIT_COEFFICIENT_RESULTS="1")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("rZF fallback did not pass the coefficient check", result.stderr)
        self.assertFalse(self.reports())

    def test_whole_invocation_fallback_keeps_classical_checks_without_ml_mi(
        self,
    ) -> None:
        replacement = self.tv.with_name("TVnr_9904_BFW_gNB_CUPHY_s0.h5")
        self.tv.rename(replacement)
        self.tv = replacement
        with h5py.File(self.tv, "r+") as tv:
            for index in range(2):
                del tv[f"bfwMlUeGrp{index}"]
        result = self.run_block()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertFalse(self.reports())
        self.assertEqual(len(self.runs.read_text().splitlines()), 2)


if __name__ == "__main__":
    unittest.main()
