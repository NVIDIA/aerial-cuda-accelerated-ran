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

"""Demonstrate the BFW callable interface with an analytic regularized-ZF example."""

import argparse
from pathlib import Path

import torch

from aerial_lls.bfw import BfwCaseConfig, BfwGroupConfig
from aerial_lls.regression.ml_tv_generators import gen_ml_tv_bfw


def estimate(
    channel: torch.Tensor, *, config: BfwCaseConfig, group: BfwGroupConfig
) -> torch.Tensor:
    """Return normalized coefficients without a trained model.

    Args:
        channel: Complex channels [PRG, antenna, layer].
        config: Case configuration, including power normalization.
        group: Group configuration, including regularization.

    Returns:
        Coefficients [antenna, layer, PRG] with the input dtype and device.
    """
    gram = channel.transpose(-2, -1) @ channel.conj()
    identity = torch.eye(gram.shape[-1], dtype=channel.dtype, device=channel.device)
    weights = torch.linalg.solve(
        gram + group.regularization * identity, channel.transpose(-2, -1)
    ).mH
    if config.power_normalization_algorithm == 0:
        weights = weights / torch.linalg.vector_norm(
            weights, dim=(-2, -1), keepdim=True
        )
    else:
        weights = weights / torch.linalg.vector_norm(weights, dim=1, keepdim=True)
        peak = weights.abs().square().sum(-1).amax(-1).sqrt()
        weights = weights / peak[:, None, None]
    return weights.permute(1, 2, 0)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case_id", type=int, nargs="?", default=9054)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dependency-tv-dir", type=Path)
    args = parser.parse_args(argv)
    artifacts = gen_ml_tv_bfw(
        args.case_id,
        output_dir=(
            args.output_dir
            if args.output_dir is not None
            else Path("vectors") / f"{args.case_id}-custom"
        ),
        device=args.device,
        dependency_tv_dir=args.dependency_tv_dir,
        beamformer=estimate,
    )
    for path in artifacts.paths:
        print(path)


if __name__ == "__main__":
    main()
