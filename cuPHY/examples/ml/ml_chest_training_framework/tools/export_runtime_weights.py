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


"""Write the runtime weight set (``params.bin``, ``params.idx``, ``hc_numerics.json``) of a deploy bundle.

    python tools/export_runtime_weights.py --bundle <deploy_bundle_dir> --out <weights_dir> [--hc_hi_clip 4.25]

The CUDA runtime is built against the result with ``-DML_CHEST_WEIGHTS_DIR=<weights_dir>`` (docs/EXPORT.md).
"""
import argparse
import hashlib
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from quant import export_runtime_weights, load_bundle  # noqa: E402


def main() -> None:
    """Export the runtime weights of a deploy bundle and print the files with their sha256."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bundle", required=True, help="deploy bundle directory (deploy_meta.json and the .pt files)")
    parser.add_argument("--out", required=True, help="output directory for params.bin, params.idx and hc_numerics.json")
    parser.add_argument("--hc_hi_clip", default="4.25",
                        help="upper clip of embed_skip_feat.direct_norm._pw.hc_hi (default 4.25 = the runtime's GELU "
                             "domain; 'none' disables the clip)")
    parser.add_argument("--device", default="cuda", help="device of the weight quantisation (cuda: see docs/EXPORT.md)")
    args = parser.parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        sys.exit("CUDA is not available: the weight scales of the reference export are computed on the GPU "
                 "(pass --device cpu to accept a possible one-ulp difference)")
    bundle = load_bundle(args.bundle, device=args.device, hc_hi_clip=None if args.hc_hi_clip.lower() == "none" else float(args.hc_hi_clip))
    for name, path in export_runtime_weights(bundle, args.out).items():
        with open(path, "rb") as handle:
            digest = hashlib.sha256(handle.read()).hexdigest()
        print(f"{name:16s} {os.path.getsize(path):9d} bytes  sha256 {digest}")


if __name__ == "__main__":
    main()
