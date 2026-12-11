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

"""Post-training calibration of a trained checkpoint: floating-point checkpoint -> deploy bundle (docs/QAT.md).

    python tools/calibrate_quant.py --config configs/examples/qat_released.json --out my_bundle \
        --train.data_version uma --model.pretrain_path <checkpoint> --model.pretrain_use_ema true

Folds the checkpoint, calibrates the clamp bounds, the FP8 scales and the boundary scales on validation batches and
writes the (post-training-quantised) deploy bundle. All other arguments are those of ``qat.py`` (config sections and
``--section.field`` overrides); ``tools/export_runtime_weights.py`` turns the bundle into the runtime weight set.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import qat  # noqa: E402


def main() -> None:
    """Run ``qat.py --calibrate_only`` with ``--out`` as the bundle directory."""
    argv = sys.argv[1:]
    if "--out" in argv:
        i = argv.index("--out")
        argv[i:i + 2] = ["--quant.bundle_dir", argv[i + 1]]
    sys.argv = [sys.argv[0]] + argv + ["--calibrate_only"]
    qat.main()


if __name__ == "__main__":
    main()
