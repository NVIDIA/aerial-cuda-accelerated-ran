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

"""Write a slim, weights-only checkpoint without the known-unused legacy tensors.

    python tools/slim_checkpoint.py in.ckpt out.ckpt

Output: {"epoch", "global_step", "state_dict", "state_dict_ema", "slim"} where
``state_dict`` holds the raw network weights (no ``ema_model.*`` copy) and
``state_dict_ema`` the EMA weights, both without the keys listed in
``models/checkpoint.py``. Optimizer / scheduler states and the pickled hyper-parameters
are not copied (the optimizer state is indexed by the old parameter list). The result
loads with ``models.load_weights`` / ``init_from_ckpt`` (raw or EMA) and with the
original code base as ``state_dict`` / ``state_dict_ema`` (the dropped keys simply stay
at their initialisation there).
"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from models.checkpoint import load_state_dict_from_ckpt, safe_load  # noqa: E402


def main() -> None:
    """Write a weights-only copy of a checkpoint."""
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src, dst = sys.argv[1], sys.argv[2]
    if os.path.abspath(src) == os.path.abspath(dst):
        sys.exit("refusing to overwrite the input checkpoint")
    ck = safe_load(src)
    out = {"epoch": ck.get("epoch"), "global_step": ck.get("global_step")}
    out["state_dict"] = load_state_dict_from_ckpt(src, use_ema=False)
    if "state_dict_ema" in ck:
        out["state_dict_ema"] = load_state_dict_from_ckpt(src, use_ema=True)
    out["slim"] = {"source": os.path.basename(src), "note": "legacy unused keys removed"}
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    torch.save(out, dst)
    n = {k: sum(v.numel() for v in out[k].values()) for k in ("state_dict", "state_dict_ema") if k in out}
    print(f"wrote {dst}: {os.path.getsize(src)} -> {os.path.getsize(dst)} bytes; tensor elements {n}")


if __name__ == "__main__":
    main()
