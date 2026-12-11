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

"""Physical panel dimensions, deterministic CFR and reciprocal port order."""

from dataclasses import replace

import pytest
import torch

from aerial_lls.channel.uma import (
    UmaArray,
    UmaConfig,
    sample_uma,
    uma_frequency_response,
)

BS_PANELS = (
    (4, 1, 2),
    (8, 2, 2),
    (16, 2, 4),
    (32, 4, 4),
    (64, 4, 8),
    (128, 8, 8),
    (256, 8, 16),
)
UE_PANELS = ((1, 1, 1), (2, 1, 1), (4, 1, 2), (8, 2, 2), (16, 2, 4), (32, 4, 4))


@pytest.mark.parametrize("bs_ports,bs_m,bs_n", BS_PANELS)
@pytest.mark.parametrize("ue_ports,ue_m,ue_n", UE_PANELS)
def test_array_sweep_has_real_physical_ports_and_reciprocal_cfr(
    bs_ports, bs_m, bs_n, ue_ports, ue_m, ue_n
):
    config = UmaConfig(
        los=False,
        bs_array=UmaArray(
            m=bs_m, n=bs_n, polarization_deg=(45.0, -45.0), pattern="directional"
        ),
        ue_array=UmaArray(
            m=ue_m, n=ue_n, polarization_deg=(0.0,) if ue_ports == 1 else (0.0, 90.0)
        ),
        velocity_mps=(3 / 3.6, 0.0, 0.0),
    )
    assert config.bs_array.num_ports == bs_ports
    assert config.ue_array.num_ports == ue_ports
    state = sample_uma(config, seed=1777, dtype=torch.float32)
    before = torch.random.get_rng_state().clone()
    kwargs = dict(
        frequencies_hz=[-48e6, 0.0, 48e6],
        times_seconds=[0.0, 0.0005],
        remove_large_scale_gain=True,
    )
    ul = uma_frequency_response(state, **kwargs)
    dl = uma_frequency_response(
        replace(state, config=replace(config, uplink=False)), **kwargs
    )
    assert ul.shape == (bs_ports, ue_ports, 3, 2)
    assert dl.shape == (ue_ports, bs_ports, 3, 2)
    assert torch.isfinite(ul).all()
    assert torch.isfinite(dl).all()
    torch.testing.assert_close(ul.transpose(0, 1), dl, rtol=0, atol=0)
    torch.testing.assert_close(torch.random.get_rng_state(), before, rtol=0, atol=0)


def test_noncanonical_new_panel_is_not_admitted_by_port_count_alone():
    with pytest.raises(ValueError):
        UmaConfig(bs_array=UmaArray(m=1, n=64, polarization_deg=(45.0, -45.0)))


@pytest.mark.gpu
@pytest.mark.parametrize("uplink", [True, False])
@pytest.mark.parametrize(
    "bs_ports,ue_ports",
    [
        (8, 1),
        (16, 2),
        (32, 1),
        (128, 2),
        (256, 1),
        (256, 2),
        (4, 4),
        (4, 8),
        (4, 16),
        (4, 32),
        (64, 2),
        (64, 4),
        (64, 8),
        (64, 16),
        (64, 32),
        (256, 32),
    ],
)
def test_expanded_array_shared_state_cir_and_cfr_match_reference_wheel(
    bs_ports, ue_ports, uplink
):
    pytest.importorskip("gpu3gppchan")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from aerial_lls.channel.uma import uma_cir
    from aerial_lls.channel.uma.wheel import sample_uma_reference
    from aerial_lls.common.antenna_arrays import canonical_bs_panel, canonical_ue_panel

    bm, bn = canonical_bs_panel(bs_ports)
    um, un, up = canonical_ue_panel(ue_ports)
    config = UmaConfig(
        los=False,
        uplink=uplink,
        velocity_mps=(3 / 3.6, 0.0, 0.0),
        bs_array=UmaArray(
            m=bm, n=bn, polarization_deg=(45.0, -45.0), pattern="directional"
        ),
        ue_array=UmaArray(
            m=um, n=un, polarization_deg=(0.0,) if up == 1 else (0.0, 90.0)
        ),
    )
    times = [0.0, 0.0005]
    reference = sample_uma_reference(
        config, seed=42, times_seconds=times, dtype=torch.float32, device="cuda:0"
    )
    actual = uma_cir(reference.realization, times_seconds=times)
    assert torch.equal(actual.delay_samples, reference.cir.delay_samples)
    expected = reference.cir.coefficients.to(actual.coefficients)
    relative = torch.linalg.vector_norm(
        actual.coefficients - expected
    ) / torch.linalg.vector_norm(expected)
    assert relative < 2e-4
    cfr = uma_frequency_response(
        reference.realization,
        times_seconds=times,
        frequencies_hz=reference.frequencies_hz,
    )
    expected_cfr = reference.cfr.to(cfr)
    assert cfr.shape == (
        (bs_ports, ue_ports, 4096, 2) if uplink else (ue_ports, bs_ports, 4096, 2)
    )
    relative_cfr = torch.linalg.vector_norm(
        cfr - expected_cfr
    ) / torch.linalg.vector_norm(expected_cfr)
    assert relative_cfr < 2e-4
    assert (
        abs(
            10
            * torch.log10(cfr.abs().square().sum() / expected_cfr.abs().square().sum())
        )
        < 0.01
    )
