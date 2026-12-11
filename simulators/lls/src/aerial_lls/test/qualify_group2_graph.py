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

"""Command parsing and dispatch for aerial_lls.regression.applications.qualification.qualify_group2_graph."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable


def _parser() -> argparse.ArgumentParser:
    import aerial_lls.regression.applications.qualification.qualify_group2_graph as _service

    component = _service._resolve_workspace()
    parser = argparse.ArgumentParser(description=_service.__doc__)
    parser.add_argument("--component-dir", type=Path, default=component)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=component / "aerial_lls-perfsim/group2_graph_qualification",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=component / "group2_graph_qualification.md",
    )
    parser.add_argument("--backend", action="append", choices=_service._BACKENDS)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--gpu-ids", default="least-loaded")
    parser.add_argument("--execution", choices=("exact", "fast"), default="fast")
    parser.add_argument("--precision", choices=("fp32", "fp64"), default="fp32")
    parser.add_argument(
        "--noise-backend", choices=("threefry", "torch"), default="torch"
    )
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--graph-warmup", type=int, default=1)
    parser.add_argument("--plan-cache-mib", type=int, default=1024)
    parser.add_argument("--frames", type=int)
    parser.add_argument("--family-frames", action="append", default=[])
    parser.add_argument(
        "--resume",
        action="store_true",
        help="reuse a complete 28-point backend/repetition JSON result",
    )
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    import aerial_lls.regression.applications.qualification.qualify_group2_graph as _service

    parser = _parser()
    args = parser.parse_args(None if argv is None else list(argv))
    if args.repetitions < 1:
        parser.error("--repetitions must be positive")
    try:
        return _service.execute(args)
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
