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

"""Command parsing and dispatch for aerial_lls.regression.applications.reporting.report_group2_graph_lifecycle."""

from __future__ import annotations

import argparse
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    import aerial_lls.regression.applications.reporting.report_group2_graph_lifecycle as _service

    parser = argparse.ArgumentParser(description=_service.__doc__)
    parser.add_argument("--prepared-json", action="append", type=Path, required=True)
    parser.add_argument("--graph-json", action="append", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/group2_graph_lifecycle.md"),
    )
    args = parser.parse_args(argv)
    report, failed = _service.build_report(
        _service._load_points(args.prepared_json),
        _service._load_points(args.graph_json),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(f"Updated {args.output}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
