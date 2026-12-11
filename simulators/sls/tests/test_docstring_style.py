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

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NUMPY_SECTION = re.compile(
    r"(?m)^\s*(?:Attributes|Examples?|Notes?|Other Parameters|Parameters|Raises|Returns|"
    r"See Also|Warns|Yields)\s*\n\s*-{3,}\s*$"
)


def test_source_docstrings_use_google_sections() -> None:
    violations = []

    for path in sorted((ROOT / "src").rglob("*.py")):
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(
                node, (ast.AsyncFunctionDef, ast.ClassDef, ast.FunctionDef, ast.Module)
            ):
                continue
            docstring = ast.get_docstring(node, clean=False)
            if docstring and NUMPY_SECTION.search(docstring):
                line = getattr(node, "lineno", 1)
                violations.append(f"{path.relative_to(ROOT)}:{line}")

    assert not violations, "NumPy-style docstring sections found:\n" + "\n".join(violations)
