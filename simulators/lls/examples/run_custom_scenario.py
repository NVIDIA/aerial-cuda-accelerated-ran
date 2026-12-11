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

"""Author, serialize, reload, and optionally run a custom PUSCH scenario."""

from __future__ import annotations

import argparse
from pathlib import Path

from _runtime import add_scenario_runtime_arguments, scenario_run_kwargs

from aerial_lls import Carrier, Grid, Pusch, Scenario


def build_scenario() -> Scenario:
    """Return a small, human-authored scenario with no case-number branch."""

    return Scenario(
        carrier=Carrier(mu=1, n_id_cell=0),
        grid=Grid(n_re=3276, n_sym=14, n_ant=4, fft_size=4096),
        channels=(
            Pusch(
                allocation_id="pusch-0",
                rnti=1,
                mcs=1,
                mcs_table=1,
                prb=range(273),
                layers=1,
                start_symbol_index=0,
                n_symbols=14,
            ),
        ),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Author and run a custom aerial_lls PUSCH scenario."
    )
    parser.add_argument("--device", default="cuda:0")
    add_scenario_runtime_arguments(parser)
    parser.add_argument(
        "--yaml",
        type=Path,
        default=Path("/tmp/aerial_lls/custom_pusch.yaml"),
        help="versioned scenario YAML destination",
    )
    parser.add_argument(
        "--author-only",
        action="store_true",
        help="write and validate YAML without running the GPU workflow",
    )
    args = parser.parse_args(argv)

    scenario = build_scenario()
    args.yaml.parent.mkdir(parents=True, exist_ok=True)
    scenario.to_yaml(args.yaml)
    loaded = Scenario.from_yaml(args.yaml)
    print(f"wrote {args.yaml} ({len(loaded.channels)} allocation)")

    if args.author_only:
        return 0
    result = loaded.run(**scenario_run_kwargs(args))
    pusch = result.pusch
    if pusch is None:
        raise RuntimeError("custom PUSCH scenario returned no PUSCH result")
    print(
        f"block_error={int(pusch.block_error.item())} "
        f"bit_errors={int(pusch.bit_errors.item())}"
    )
    return int(bool(pusch.block_error.item()))


if __name__ == "__main__":
    raise SystemExit(main())
