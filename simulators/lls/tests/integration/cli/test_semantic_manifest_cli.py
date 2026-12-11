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

"""The manifest comparator is usable as a reproducible command boundary."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import torch

from aerial_lls.validation.semantic import SemanticTrace, TracePoint, TracePointId
from tests._paths import PROJECT_ROOT


def test_manifest_comparator_cli_reports_equal(tmp_path: Path) -> None:
    trace = SemanticTrace("synthetic:1", "test", configuration={"size": 2})
    trace.capture(
        TracePoint(
            identity=TracePointId("synthetic", "output"),
            axes=("sample",),
            producer="test",
            consumers=("validator",),
            provenance="synthetic",
        ),
        torch.tensor([1.0, 2.0]),
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(trace.manifest().to_dict()))
    root = PROJECT_ROOT
    tool = root / "tools" / "compare_semantic_manifests.py"
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(root / "src")
    result = subprocess.run(
        [sys.executable, str(tool), str(manifest), str(manifest)],
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["equal"] is True
