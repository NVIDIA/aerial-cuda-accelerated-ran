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

"""Demonstrate the channel-estimation interface with a simple pilot interpolator."""

import argparse
import math
from pathlib import Path

import torch

from aerial_lls.pusch import PuschCaseConfig
from aerial_lls.regression.ml_tv_generators import gen_ml_tv_pusch


def estimate(ls_pilots: torch.Tensor, *, config: PuschCaseConfig) -> torch.Tensor:
    """Return a nearest-neighbor estimate; no trained model is needed.

    Args:
        ls_pilots: Read-only complex pilots [6 * n_prb, n_layers, n_rx],
            after DMRS descrambling and OCC combination for one position.
        config: Resolved case configuration for that DMRS position.

    Returns:
        Physical-scale complex channel [n_rx, n_layers, n_subcarriers],
        with the pilots' dtype/device and zeros outside the allocation.
    """
    output = ls_pilots.new_zeros(
        (ls_pilots.shape[2], ls_pilots.shape[1], config.carrier.subcarriers)
    )
    first = 12 * (config.allocation.start_prb_one_based - 1)
    band = ls_pilots.permute(2, 1, 0).repeat_interleave(2, dim=-1)
    scale = 1 if config.dmrs.cdm_groups_without_data == 1 else 1 / math.sqrt(2)
    output[..., first : first + band.shape[-1]] = band * scale
    return output


def main(argv: list[str] | None = None) -> None:
    """Generate the example vector and print its artifact paths.

    Args:
        argv: CLI arguments; None reads the process command line.

    Returns:
        None.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-dir", type=Path, default=Path("vectors/7201-custom"))
    args = parser.parse_args(argv)
    artifacts = gen_ml_tv_pusch(
        7201, channel_estimator=estimate, output_dir=args.output_dir, device=args.device
    )
    for path in artifacts.paths:
        print(path)


if __name__ == "__main__":
    main()
