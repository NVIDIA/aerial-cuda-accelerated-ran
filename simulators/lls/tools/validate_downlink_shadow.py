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

"""Run representative exact-mode witnesses for the DL-spine migration."""

from __future__ import annotations

import argparse

if __package__:
    from .downlink_shadow import (
        REPRESENTATIVE_DOWNLINK_SHADOW_CASES,
        execute_representative_downlink_shadow_case,
    )
else:
    from downlink_shadow import (
        REPRESENTATIVE_DOWNLINK_SHADOW_CASES,
        execute_representative_downlink_shadow_case,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "cases",
        nargs="*",
        choices=tuple(case.name for case in REPRESENTATIVE_DOWNLINK_SHADOW_CASES),
        help="registered representative names; the default runs all",
    )
    parser.add_argument("--device", default="cuda:0")
    arguments = parser.parse_args()
    selected = set(arguments.cases)
    cases = tuple(
        case
        for case in REPRESENTATIVE_DOWNLINK_SHADOW_CASES
        if not selected or case.name in selected
    )
    for case in cases:
        _accepted, snapshot = execute_representative_downlink_shadow_case(
            case, device=arguments.device
        )
        tensor_shapes = ", ".join(
            f"{name}={tuple(value.shape)}" for name, value in snapshot.tensors
        )
        print(
            f"{case.name}: TC{case.case_id} pass={snapshot.passed} "
            f"detected={snapshot.detected} "
            f"errors={snapshot.detection_error_count} "
            f"rng={snapshot.rng_final_offset} {tensor_shapes}"
        )


if __name__ == "__main__":
    main()
