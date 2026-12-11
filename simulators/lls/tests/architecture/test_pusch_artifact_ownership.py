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

"""Stable ownership boundaries for PUSCH artifact serialization."""

from __future__ import annotations

import ast

from aerial_lls.artifacts import pusch as facade
from aerial_lls.artifacts.pusch_cuphy import (
    write_pusch_ue_cuphy,
    write_pusch_ue_cuphy_multi,
)
from aerial_lls.artifacts.pusch_fapi import write_pusch_fapi_core
from aerial_lls.artifacts.pusch_gnb import write_pusch_gnb_core
from aerial_lls.artifacts.pusch_multi import (
    write_pusch_fapi_core_multi,
    write_pusch_gnb_core_multi,
)
from tests._paths import PROJECT_ROOT


def test_compatibility_facade_preserves_every_public_writer() -> None:
    assert facade.compare_h5_exact.__module__ == "aerial_lls.artifacts.pusch"
    assert facade.write_pusch_ue_cuphy is write_pusch_ue_cuphy
    assert facade.write_pusch_ue_cuphy_multi is write_pusch_ue_cuphy_multi
    assert facade.write_pusch_gnb_core is write_pusch_gnb_core
    assert facade.write_pusch_fapi_core is write_pusch_fapi_core
    assert facade.write_pusch_gnb_core_multi is write_pusch_gnb_core_multi
    assert facade.write_pusch_fapi_core_multi is write_pusch_fapi_core_multi


def test_legacy_private_helpers_remain_available_from_facade() -> None:
    expected = {
        "_INVALID_FAPI_OVERRIDES",
        "_artifact_dmrs_positions",
        "_low_papr_parameters",
        "_padded_fapi_v3_csi2_fields",
        "_quantize_post_eq_sinr",
        "_quantize_sinr",
        "_receiver_uci_output",
        "_structured_complex",
        "_structured_complex_fp16",
    }
    assert not {name for name in expected if not hasattr(facade, name)}


def test_split_modules_keep_one_directional_dependencies() -> None:
    artifact_root = PROJECT_ROOT / "src" / "aerial_lls" / "artifacts"
    forbidden = {
        "pusch_schema.py": {
            "aerial_lls.artifacts.pusch_cuphy",
            "aerial_lls.artifacts.pusch_fapi",
            "aerial_lls.artifacts.pusch_gnb",
            "aerial_lls.artifacts.pusch_multi",
        },
        "pusch_cuphy.py": {
            "aerial_lls.artifacts.pusch_fapi",
            "aerial_lls.artifacts.pusch_gnb",
            "aerial_lls.artifacts.pusch_multi",
        },
        "pusch_gnb.py": {
            "aerial_lls.artifacts.pusch_cuphy",
            "aerial_lls.artifacts.pusch_fapi",
            "aerial_lls.artifacts.pusch_multi",
        },
        "pusch_fapi.py": {
            "aerial_lls.artifacts.pusch_cuphy",
            "aerial_lls.artifacts.pusch_gnb",
            "aerial_lls.artifacts.pusch_multi",
        },
    }
    for filename, blocked in forbidden.items():
        tree = ast.parse((artifact_root / filename).read_text(encoding="utf-8"))
        imports = {
            (f"aerial_lls.artifacts.{node.module}" if node.level else node.module)
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module is not None
        }
        assert not imports.intersection(blocked), filename


def test_facade_and_owned_modules_remain_bounded() -> None:
    artifact_root = PROJECT_ROOT / "src" / "aerial_lls" / "artifacts"
    limits = {
        "pusch.py": 100,
        "pusch_schema.py": 900,
        "pusch_cuphy.py": 200,
        "pusch_gnb.py": 900,
        # Typed private phases preserve the established writer ownership.
        "pusch_fapi.py": 1100,
        "pusch_multi.py": 1400,
    }
    for filename, limit in limits.items():
        line_count = len(
            (artifact_root / filename).read_text(encoding="utf-8").splitlines()
        )
        assert line_count <= limit, f"{filename}: {line_count} > {limit}"
