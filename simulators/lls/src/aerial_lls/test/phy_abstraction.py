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

"""Command parsing and dispatch for aerial_lls.phy_abstraction.workflow."""

from __future__ import annotations

import argparse
import math
from decimal import Decimal, InvalidOperation
from pathlib import Path


def _integers(value):
    try:
        result = []
        for part in value.split(","):
            ends = part.split(":")
            result.extend(
                range(int(ends[0]), int(ends[1]) + 1)
                if len(ends) == 2
                else (int(part),)
            )
        return tuple(result)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "use comma-separated integers or inclusive a:b ranges"
        ) from error


def _snrs(value):
    try:
        if ":" in value:
            start, stop, step = (Decimal(item) for item in value.split(":"))
            if not all(v.is_finite() for v in (start, stop, step)):
                raise ValueError("non-finite range")
            if step <= 0 or stop < start:
                raise ValueError("range must increase")
            count = (stop - start) // step + 1
            if count > 10000:
                raise ValueError("too many SNR points")
            values = tuple(float(start + i * step) for i in range(int(count)))
        else:
            values = tuple(float(item) for item in value.split(","))
    except (ValueError, InvalidOperation) as error:
        raise argparse.ArgumentTypeError(
            "use comma-separated SNR points or start:stop:positive-step (at most 10000 points)"
        ) from error
    if (
        not values
        or any(not math.isfinite(v) for v in values)
        or any(a >= b for a, b in zip(values, values[1:]))
    ):
        raise argparse.ArgumentTypeError(
            "SNR points must be finite and strictly increasing"
        )
    return values


def main(argv=None):
    import aerial_lls.phy_abstraction.workflow as _service

    parser = argparse.ArgumentParser(description=_service.__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser(
        "generate", help="measure AWGN curves and write flat JSON"
    )
    generate.add_argument("--mcs", type=_integers, default=tuple(range(28)))
    generate.add_argument("--prbs", type=_integers, default=(1,))
    generate.add_argument("--layers", type=_integers, default=(1,))
    generate.add_argument(
        "--snr",
        type=_snrs,
        required=True,
        help="SNR points in dB, e.g. --snr=-6,-4,-2,0 or --snr=-6:0:2",
    )
    generate.add_argument("--data-re-per-prb", type=int, default=142)
    generate.add_argument(
        "--max-trials", type=int, default=4096, help="maximum CB trials per SNR point"
    )
    generate.add_argument("--target-errors", type=int, default=100)
    generate.add_argument("--replicas", type=int, default=16)
    generate.add_argument(
        "--base", type=Path, help="read-only existing bank to update in the new output"
    )
    calibration = commands.add_parser(
        "calibrate", help="measure a fading channel and fit its beta JSON"
    )
    calibration.add_argument("--awgn", type=Path, required=True)
    calibration.add_argument("--channel", choices=("tdl-a", "uma"), required=True)
    calibration.add_argument("--prbs", type=_integers, default=None)
    calibration.add_argument("--symbols", type=int, default=13)
    calibration.add_argument(
        "--report",
        type=Path,
        help="optional raw measurement report (not a runtime table)",
    )
    calibration.add_argument(
        "--channels", type=int, default=8, help="training channel realizations"
    )
    calibration.add_argument("--validation-channels", type=int, default=4)
    calibration.add_argument(
        "--trials", type=int, default=128, help="whole transport trials per channel/SNR"
    )
    for command in (generate, calibration):
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--device", default="cuda:0")
        command.add_argument("--seed", type=int, default=20261003)
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    try:
        if command == "generate":
            args["snr_db"] = args.pop("snr")
            _service.generate_awgn(**args)
        else:
            _service.calibrate(**args)
    except (ValueError, TypeError, FileExistsError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
