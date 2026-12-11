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

"""Compare two semantic-manifest JSON files and report the first divergence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from aerial_lls.validation.semantic import SemanticManifest, compare_manifests


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    reference = SemanticManifest.from_dict(json.loads(args.reference.read_text()))
    candidate = SemanticManifest.from_dict(json.loads(args.candidate.read_text()))
    result = compare_manifests(reference, candidate)
    print(
        json.dumps(
            {
                "equal": result.equal,
                "compared_points": result.compared_points,
                "first_divergence": None
                if result.first_divergence is None
                else {
                    "trace_point": result.first_divergence.trace_point,
                    "category": result.first_divergence.category,
                    "detail": result.first_divergence.detail,
                    "max_abs_error": result.first_divergence.max_abs_error,
                },
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if result.equal else 1


if __name__ == "__main__":
    raise SystemExit(main())
