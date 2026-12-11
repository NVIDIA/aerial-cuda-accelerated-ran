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

"""Legacy PRACH conversion keeps timing, layout and backend fallback behavior."""

from __future__ import annotations

import importlib

import numpy as np
import pytest
import torch

from aerial_lls.interop.matlab.structure import struct

conversion = importlib.import_module("aerial_lls.prach.convertPreamble")


def _conversion_inputs(rate_ratio):
    basic_time = 1 / (480000 * 4096)
    sample_period = 1 / (15000 * 256)
    carrier = struct(
        mu=0,
        T_c=basic_time,
        T_samp=sample_period,
        N_u_mu=131072,
        k_const=64,
        Nfft=256,
        N_samp_slot=3840,
    )
    generator = np.random.default_rng(42)
    sequence = generator.normal(size=139) + 1j * generator.normal(size=139)
    preamble = struct(
        startRaSym=0,
        delta_f_RA=15000,
        N_CP_RA=18432,
        K=rate_ratio,
        k1=0,
        kBar=0,
        N_u=131072 * rate_ratio,
        L_RA=139,
        n_slot_RA_sel=0,
        y_uv=sequence,
        sampRate=[2],
        fir=[{"coef": np.array([0.25, 0.5, 0.25])}],
    )
    return preamble, carrier


@pytest.mark.parametrize("rate_ratio", [1, 2])
@pytest.mark.parametrize("backend", ["numpy", "cpu", "cuda:0"])
def test_conversion_reuses_resolved_layouts_and_preserves_fallback(
    monkeypatch, rate_ratio, backend
):
    if backend == "cuda:0" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    preamble, carrier = _conversion_inputs(rate_ratio)
    observations = []
    convert_gnb = conversion._convert_prach_gnb_samples

    def observe(*, prach, carrier, timing, frequency, n_cp_l_mu):
        observations.append((timing, frequency))
        assert frequency.sample_rate_ratio == rate_ratio
        assert timing.sample_period_seconds == carrier.T_samp
        return convert_gnb(
            prach=prach,
            carrier=carrier,
            timing=timing,
            frequency=frequency,
            n_cp_l_mu=n_cp_l_mu,
        )

    monkeypatch.setattr(conversion, "_convert_prach_gnb_samples", observe)
    assert conversion._convert_preamble_impl(preamble, carrier, "UE") is preamble
    samples = np.zeros(carrier.N_samp_slot, dtype=np.complex128)
    start = preamble.preambleSampStart
    samples[start : start + preamble.preambleSamp.size] = preamble.preambleSamp
    preamble.rxSamp = (
        samples if backend == "numpy" else torch.from_numpy(samples).to(backend)
    )
    received_input = preamble.rxSamp
    assert conversion._convert_preamble_impl(preamble, carrier, "gNB") is preamble
    assert len(observations) == (2 if rate_ratio != 1 and backend != "numpy" else 1)
    assert all(
        timing is observations[0][0] and frequency is observations[0][1]
        for timing, frequency in observations
    )
    assert preamble.NrepRx == 1
    actual = preamble.y_uv_rx
    if isinstance(actual, torch.Tensor):
        assert actual.device.type == ("cuda" if backend == "cuda:0" else "cpu")
        actual = actual.cpu().numpy()
    assert actual.shape == (1, 139)
    if rate_ratio == 1:
        assert preamble.rxSamp is received_input
        np.testing.assert_allclose(actual[0], preamble.y_uv, rtol=1e-12, atol=1e-12)
    elif backend != "numpy":
        assert isinstance(preamble.rxSamp, np.ndarray)
