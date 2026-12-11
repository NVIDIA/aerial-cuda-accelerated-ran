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

"""Thin command-line front door for :mod:`aerial_sls` — a config override layer.

The CLI carries **no** orchestration of its own: it assembles a config (TOML +
overrides), builds a Simulation, runs it, and prints results.summary().

Surface (precedence: ``defaults < --config < --set < aliases``):

* ``--config PATH``        load this TOML; if omitted, start from the in-code
  block defaults.
* ``--set section.key=V``  generic override whose key is *literally* the TOML
  dotted path. Repeatable. The value is light-coerced (``int`` -> ``float`` ->
  ``bool`` from ``true``/``false`` -> else ``str``).
* ``--seed N``             alias for ``--set simulation.seed=N``.
* ``--device D``           alias for ``--set runtime.device=D``.
* ``--skip-memory-check``  bypass host/device memory preflight checks.
* ``--dump-lls DIRECTORY`` export downlink LLS inputs; default: median-throughput cell.
* ``--dump-cells SELECTOR`` select ``median``, ``all``, or comma-separated cell IDs.

Aliases win over a conflicting ``--set`` for the same path. The former bespoke
flags are all reachable via ``--set`` (e.g. ``--set scene.num_tiers=2``,
``--set scene.num_ues_cell=20``, ``--set simulation.num_slots=100``,
``--set channel.backend=native``, ``--set runtime.dtype=float32``); only
``--seed`` / ``--device`` remain as shorthands. The memory bypass and LLS dump
are run options, not TOML keys. Run ``aerial-sls --help`` for
the flag -> TOML-key table.
"""

from __future__ import annotations

import argparse
from typing import Any, Literal

from .api import Simulation
from .api._errors import SimError
from .channel import ChannelBackendError
from .loader import ConfigError, load_blocks

__all__ = ["build_parser", "collect_overrides", "main"]

# alias flag dest -> the TOML dotted path it expands to.
_ALIASES: dict[str, str] = {
    "seed": "simulation.seed",
    "device": "runtime.device",
}

_EXPECTED_CLI_ERRORS = (
    FileNotFoundError,
    ConfigError,
    SimError,
    ChannelBackendError,
    NotImplementedError,
    MemoryError,
)

_EPILOG = """\
flag -> TOML key mapping:
  --seed N             ->  simulation.seed      = N
  --device D           ->  runtime.device       = D
  --set section.key=V  ->  <literal TOML path>  = V   (repeatable)
  --skip-memory-check ->  run option; bypass memory preflight (no TOML key)
  --dump-lls DIRECTORY -> run option; export LLS inputs (no TOML key)
  --dump-cells SELECTOR -> run option; median (default), all, or 1,2,3

precedence: defaults < --config < --set < aliases  (an alias wins a path clash)

examples:
  aerial-sls --config params.toml
  aerial-sls --config params.toml --seed 7 --set runtime.device=cpu
  aerial-sls --set scene.num_tiers=2 --set simulation.num_slots=100
  aerial-sls --set channel.backend=native
"""


def _dump_cell_selection(value: str) -> Literal["median"] | tuple[int, ...] | None:
    """Translate a CLI cell selector to the existing dump_lls API contract."""
    if value == "median":
        return "median"
    if value == "all":
        return None
    message = "expected median, all, or comma-separated unique positive cell IDs"
    try:
        cells = tuple(int(part) for part in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError(message) from error
    if any(cell < 1 for cell in cells) or len(set(cells)) != len(cells):
        raise argparse.ArgumentTypeError(message)
    return cells


def build_parser() -> argparse.ArgumentParser:
    """Build the ``aerial-sls`` parser for simulation and optional LLS export.

    Returns:
        argparse.ArgumentParser: Parser for TOML loading, scalar overrides,
        memory checks, and optional LLS export for selected cells.
    """
    parser = argparse.ArgumentParser(
        prog="aerial-sls",
        description=(
            "Run the Aerial downlink FDD or TDD system-level simulation from a TOML config "
            "(or in-code defaults) and print a KPI summary."
        ),
        epilog=_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        metavar="PATH",
        default=None,
        help="TOML config to load; if omitted, start from the in-code block defaults.",
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        metavar="section.key=value",
        action="append",
        default=[],
        help="override a config value; the key is the literal TOML dotted path. "
        "Repeatable. Value coerced int/float/bool/str.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="alias for --set simulation.seed=<seed>.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="alias for --set runtime.device=<device> (e.g. 'cpu', 'cuda').",
    )
    parser.add_argument(
        "--skip-memory-check",
        action="store_true",
        help="bypass host/device memory preflight; runtime history-growth checks remain enabled.",
    )
    parser.add_argument(
        "--dump-lls",
        metavar="DIRECTORY",
        help="export downlink LLS inputs to a new directory; defaults to the median cell",
    )
    parser.add_argument(
        "--dump-cells",
        metavar="SELECTOR",
        type=_dump_cell_selection,
        default=argparse.SUPPRESS,
        help="with --dump-lls: median (default), all, or comma-separated one-based cell IDs",
    )
    return parser


def _coerce_value(text: str) -> Any:
    """Light scalar coercion for a ``--set`` value: bool -> int -> float -> str."""
    low = text.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        pass
    return text


def collect_overrides(args: argparse.Namespace) -> dict[str, Any]:
    """Assemble the ``{dotted-path: value}`` override map from parsed args.

    ``--set`` entries are applied first, then the aliases (``--seed`` /
    ``--device``), so an alias wins over a conflicting ``--set`` for the same path.
    """
    overrides: dict[str, Any] = {}
    for item in args.overrides:
        if "=" not in item:
            raise SystemExit(f"aerial-sls: --set expects 'section.key=value', got {item!r}.")
        key, _, value = item.partition("=")
        overrides[key.strip()] = _coerce_value(value)
    for dest, path in _ALIASES.items():
        val = getattr(args, dest)
        if val is not None:
            overrides[path] = val
    return overrides


def main(argv: list[str] | None = None) -> None:
    """Assemble configuration, run a simulation, optionally export LLS, and print KPIs.

    Args:
        argv: Command-line arguments without the executable name; ``None`` reads
            the process arguments.

    Returns:
        None. Prints the network KPI summary and, when requested, writes LLS
        inputs for the selected cells (median-throughput cell by default).

    Raises:
        SystemExit: Arguments, configuration, or expected simulation/export
            operations fail; the message describes the failure.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.dump_lls and hasattr(args, "dump_cells"):
        parser.error("--dump-cells requires --dump-lls")
    overrides = collect_overrides(args)
    try:
        blocks, sim_cfg, runtime = load_blocks(args.config, overrides=overrides)
        simulation = Simulation(**blocks, sim=sim_cfg, runtime=runtime.to_context())
        if sim_cfg.seed is not None and not args.dump_lls:
            simulation.gen_drop(seed=sim_cfg.seed, skip_memory_check=args.skip_memory_check)
        if args.dump_lls:
            try:
                results = simulation.dump_lls(
                    args.dump_lls,
                    cells=getattr(args, "dump_cells", "median"),
                    num_slots=sim_cfg.num_slots,
                    skip_memory_check=args.skip_memory_check,
                )
            except (ValueError, TypeError, OSError) as exc:
                raise SystemExit(f"aerial-sls: {exc}") from exc
        else:
            results = simulation.run(
                num_slots=sim_cfg.num_slots, skip_memory_check=args.skip_memory_check
            )
    except _EXPECTED_CLI_ERRORS as exc:
        raise SystemExit(f"aerial-sls: {exc}") from exc
    print(results.summary())
