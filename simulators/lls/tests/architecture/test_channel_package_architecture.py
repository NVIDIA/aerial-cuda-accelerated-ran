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

"""Common public architecture checks for every physical-channel package."""

from __future__ import annotations

import importlib
import inspect
from pathlib import Path

import aerial_lls

CHANNELS = (
    "ssb",
    "pdcch",
    "pdsch",
    "csirs",
    "bfw",
    "prach",
    "srs",
    "pucch",
    "pusch",
)

RF_TX_CHANNELS = ("ssb", "pdcch", "pdsch", "csirs", "prach", "srs", "pucch", "pusch")
RF_RX_CHANNELS = ("ssb", "pdcch", "pdsch", "csirs", "prach", "srs", "pucch", "pusch")


def _package_root() -> Path:
    return Path(inspect.getfile(aerial_lls)).resolve().parent


def test_every_channel_exposes_config_workflow_and_contract_modules() -> None:
    root = _package_root()
    for channel in CHANNELS:
        package = root / channel
        assert (package / "config.py").is_file(), channel
        assert (package / "workflow.py").is_file(), channel
        assert (package / "contracts.py").is_file(), channel


def test_every_rf_channel_exposes_directional_numerical_boundaries() -> None:
    root = _package_root()
    for channel in RF_TX_CHANNELS:
        assert (root / channel / "transmitter.py").is_file(), channel
    for channel in RF_RX_CHANNELS:
        assert (root / channel / "receiver.py").is_file(), channel


def test_directional_entry_points_are_public() -> None:
    entry_points = {
        "ssb": ("transmit_ssb", "receive_ssb"),
        "pdcch": ("transmit_pdcch", "receive_pdcch"),
        "pdsch": ("transmit_pdsch", "receive_pdsch"),
        "csirs": ("transmit_csirs", "receive_csirs"),
        "bfw": ("generate_bfw",),
        "prach": ("transmit_prach", "detect_prach"),
        "srs": ("transmit_srs", "detect_srs"),
        "pucch": ("transmit_pucch", "detect_pucch"),
        "pusch": ("transmit_eager", "receive_pusch"),
    }
    for channel, names in entry_points.items():
        package = importlib.import_module(f"aerial_lls.{channel}")
        for name in names:
            assert callable(getattr(package, name)), (channel, name)


def test_every_channel_exposes_a_typed_case_configuration() -> None:
    type_names = {
        "ssb": "SsbCaseConfig",
        "pdcch": "PdcchCaseConfig",
        "pdsch": "PdschCaseConfig",
        "csirs": "CsirsCaseConfig",
        "bfw": "BfwCaseConfig",
        "prach": "PrachCaseConfig",
        "srs": "SrsCaseConfig",
        "pucch": "PucchCaseConfig",
        "pusch": "PuschCaseConfig",
    }
    for channel, type_name in type_names.items():
        package = importlib.import_module(f"aerial_lls.{channel}")
        assert isinstance(getattr(package, type_name), type), channel


def test_mixed_downlink_spine_uses_public_channel_facades() -> None:
    root = _package_root()
    plan_source = (root / "sim" / "slots" / "downlink_plan.py").read_text()
    receiver_source = (root / "sim" / "slots" / "downlink_receiver.py").read_text()
    forbidden = (
        "ssb._kernels.genSsb",
        "pdcch._kernels.genPdcch",
        "pdsch._kernels.genPdsch",
        "csirs._kernels.genCsirs",
        "bfw._kernels.genBfw",
        "ssb._kernels.detSsb",
        "pdcch._kernels.detPdcch",
        "pdsch._kernels.detPdsch",
        "csirs._kernels.detCsirs",
    )
    for value in forbidden:
        assert value not in plan_source
        assert value not in receiver_source


def test_legacy_dl_tx_modules_are_retired() -> None:
    root = _package_root()
    for channel in ("ssb", "pdcch", "pdsch", "csirs", "bfw"):
        assert not (root / channel / "tx.py").exists(), channel


def test_translated_whole_channel_entries_use_semantic_modules() -> None:
    root = _package_root()
    for channel in ("ssb", "pdcch", "pdsch", "csirs", "bfw"):
        assert not (root / channel / "_compat").exists(), channel
        transmitter = (root / channel / "transmitter.py").read_text()
        assert any(f".{name}" in transmitter for name in ("waveform", "generator")), (
            channel
        )


def test_channel_packages_have_no_parallel_compatibility_processors() -> None:
    root = _package_root()
    for channel in CHANNELS:
        names = {path.name for path in (root / channel).glob("*.py")}
        assert not {
            name
            for name in names
            if "accepted_syspar" in name or name.startswith("compat_")
        }, channel
