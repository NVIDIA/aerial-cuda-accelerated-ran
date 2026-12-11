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

"""Generate a MATLAB-compatible LLS simulation template."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from aerial_lls.sim.runsim.config_template import genCfgTemplate as genCfgTemplate


def main(argv: list[str] | None = None) -> int:
    import aerial_lls.sim.runsim.config_template as _service

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--direction",
        choices=("DL", "UL"),
        default="DL",
        help="generate a downlink or uplink allocation template (default: DL)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("cfg_template.yaml"),
        help="destination YAML path (default: cfg_template.yaml)",
    )
    args = parser.parse_args(argv)
    _service.genCfgTemplate(args.output, args.direction)
    print(f"Generated {args.direction} configuration template: {args.output}")
    return 0


def __getattr__(name: str):
    if name == "genCfgTemplate":
        from aerial_lls.sim.runsim.config_template import genCfgTemplate as value

        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["main", "genCfgTemplate"]


if __name__ == "__main__":
    raise SystemExit(main())
