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

"""Numerics policy: full FP16 accumulation in FP16 GEMMs (matches an FP16 inference engine).

PyTorch accumulates FP16 GEMMs in FP32 by default, which reports optimistic accuracy
compared with a deployment target that accumulates in FP16. ``train.py`` and
``eval_prb.py`` therefore call :func:`enable_full_fp16_accumulation` at start-up.
TF32 is disabled so FP32 code stays true FP32.
"""
import torch


def enable_full_fp16_accumulation(verbose: bool = True) -> bool:
    """Allow FP16 accumulation in FP16 GEMMs (inference-engine numerics)."""
    m = torch.backends.cuda.matmul
    ok = hasattr(m, "allow_fp16_accumulation")
    if ok:
        m.allow_fp16_accumulation = True
        m.allow_fp16_reduced_precision_reduction = True
    m.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if verbose:
        print(f"[precision] full-FP16 accumulation = {getattr(m, 'allow_fp16_accumulation', None)}"
              f"{'' if ok else ' (flag missing: torch too old, FP32 accumulation is used)'}")
    return bool(getattr(m, "allow_fp16_accumulation", False))


def disable_full_fp16_accumulation() -> None:
    """Restore FP32 accumulation in FP16 GEMMs."""
    m = torch.backends.cuda.matmul
    if hasattr(m, "allow_fp16_accumulation"):
        m.allow_fp16_accumulation = False
