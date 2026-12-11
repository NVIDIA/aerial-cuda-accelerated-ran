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

"""Line-by-line translation seed for ``nr_matlab/channel/addNoise.m``."""

from __future__ import annotations

import numpy as np
import torch

from aerial_lls.runtime.numerical_policy import active_noise_backend


def addNoise(txSamp, SNR, SimCtrl=None):
    gen_tv = bool(getattr(getattr(SimCtrl, "genTV", None), "enable", False))
    if (
        isinstance(txSamp, torch.Tensor)
        and active_noise_backend(for_tv=gen_tv) == "torch"
    ):
        return _add_noise_torch(txSamp, SNR, SimCtrl)
    dim = np.shape(txSamp)
    normal = _matlab_rng_randn(SimCtrl, 2 * int(np.prod(dim)))
    if normal is None:
        real_noise = np.random.randn(*dim)
        imag_noise = np.random.randn(*dim)
    else:
        n = int(np.prod(dim))
        real_noise = normal[:n].reshape(dim, order="F")
        imag_noise = normal[n:].reshape(dim, order="F")
    noise = np.sqrt(10 ** (-SNR / 10)) * np.sqrt(0.5) * (real_noise + 1j * imag_noise)
    if isinstance(txSamp, torch.Tensor):
        return txSamp + torch.as_tensor(noise, dtype=txSamp.dtype, device=txSamp.device)
    rxSamp = txSamp + noise
    return rxSamp


def _add_noise_torch(txSamp, SNR, SimCtrl=None):
    """Draw from the simulation owner, or PyTorch's ambient device generator.

    Without SimCtrl, the caller owns seeding and RNG-state scopes; successive
    calls advance the device-default generator just as the NumPy path does.
    Managed simulations retain their independent, case-seeded stream.
    """

    generator = (
        None if SimCtrl is None else _simulation_noise_generator(SimCtrl, txSamp.device)
    )
    real_dtype = txSamp.real.dtype
    real_noise = torch.randn(
        txSamp.shape,
        dtype=real_dtype,
        device=txSamp.device,
        generator=generator,
    )
    imag_noise = torch.randn(
        txSamp.shape,
        dtype=real_dtype,
        device=txSamp.device,
        generator=generator,
    )
    scale = float(np.sqrt(10 ** (-float(SNR) / 10)) * np.sqrt(0.5))
    return txSamp + torch.complex(real_noise, imag_noise) * scale


def _simulation_noise_generator(SimCtrl, device):
    """Retain one seeded noise generator per device on its simulation owner."""
    generators = getattr(SimCtrl, "_lls_fast_noise_generators", None)
    if generators is None:
        generators = {}
        SimCtrl._lls_fast_noise_generators = generators
    key = str(device)
    generator = generators.get(key)
    if generator is None:
        stream = getattr(SimCtrl, "matlabRngStream", None)
        case_seed = int(getattr(stream, "seed", 0))
        # Keep fast noise independent from payload/channel streams and from
        # worker scheduling while remaining repeatable for a selected case.
        noise_seed = (case_seed ^ 0x4E525059334E4F49) % (2**63 - 1)
        generator = torch.Generator(device=device)
        generator.manual_seed(noise_seed)
        generators[key] = generator
    return generator


def _matlab_rng_randn(SimCtrl, n_values):
    if SimCtrl is None or not hasattr(SimCtrl, "matlabRngStream"):
        return None
    return SimCtrl.matlabRngStream.randn(n_values)
