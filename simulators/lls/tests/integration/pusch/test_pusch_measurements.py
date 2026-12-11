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


"""Source-double measurement/rounding boundaries for P2P PUSCH channels."""

from collections.abc import Callable
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from aerial_lls.artifacts.pusch_fapi import _quantize_pusch_fapi_indication_fields
from aerial_lls.artifacts.pusch_schema import (
    _quantize_post_eq_sinr,
    _quantize_sinr,
    _quantize_sinr_ehq,
)
from aerial_lls.catalogs.mixed_uplink.model import build_ulmix_case_config
from aerial_lls.pusch import PuschCaseConfig
from aerial_lls.pusch.gentv_catalog import gentv_manifest
from aerial_lls.pusch.indications import receiver_measurements
from aerial_lls.runtime import ExecutionPolicy
from aerial_lls.sim.slots.uplink import UlMixCasePlan


@pytest.fixture
def p2p_config() -> PuschCaseConfig:
    base = PuschCaseConfig.from_semantic_manifest(gentv_manifest(7208))
    return replace(base, channel=replace(base.channel, channel_type="P2P"))


@pytest.mark.parametrize(
    "quantizer, value, expected",
    (
        (_quantize_post_eq_sinr, 18.145017623901367, 9073),
        (_quantize_sinr_ehq, 14.7269926071167, 7363),
        (_quantize_sinr, -0.3429986834526062, -171),
    ),
)
def test_identity_channel_uses_source_rounding_without_awgn_legacy_guards(
    p2p_config: PuschCaseConfig,
    quantizer: Callable[[float, PuschCaseConfig], int],
    value: float,
    expected: int,
) -> None:
    assert quantizer(value, p2p_config) == expected


def test_identity_channel_retains_double_measurements_until_indication_encoding(
    p2p_config: PuschCaseConfig,
) -> None:
    # saveTV_FAPI copies the double measurement before casting the PDU to single.
    sinr = 1.00099999
    n_sc = p2p_config.carrier.subcarriers
    estimate = torch.full(
        (1, 1, n_sc), np.sqrt(10 ** ((sinr + 0.5) / 10)), dtype=torch.complex128
    )
    noise = torch.ones((1, 1), dtype=torch.float64)
    rx = SimpleNamespace(
        receive_grid=torch.ones((n_sc, 14, 1), dtype=torch.complex128),
        trace={
            "channel_estimate": estimate,
            "channel_early_estimate": estimate,
            "early_noise_variance": noise,
        },
        equalizer=SimpleNamespace(
            noise_variance=noise,
            noise_variance_per_dmrs=noise,
            residual_error=torch.ones((1, n_sc, 1), dtype=torch.float64),
        ),
    )
    measurements = receiver_measurements(p2p_config, SimpleNamespace(receiver=rx))
    assert measurements["sinr"].dtype == np.float64
    assert measurements["sinr"][0, 0] == pytest.approx(sinr, abs=1e-13)
    encoded = _quantize_pusch_fapi_indication_fields(p2p_config, measurements, 0.0, 1)
    assert encoded["sinr"] == 500


@pytest.mark.slow
@pytest.mark.parametrize("device", ("cpu", pytest.param("cuda", marks=pytest.mark.gpu)))
@pytest.mark.parametrize(
    "case_id, user_index, measurement, expected, absolute_tolerance",
    (
        (9222, 1, "sinr_ehq", 0.0017464426346123219, 0.0),
        (9344, 0, "sinr_ehq", 0.00023562474234495312, 0.0),
        (9283, 0, "cfo_hz", 0.09948930889368057, 1e-5),
    ),
)
def test_p2p_mmse_measurements_match_matlab_precision(
    case_id: int,
    user_index: int,
    measurement: str,
    expected: float,
    absolute_tolerance: float,
    device: str,
) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        config = build_ulmix_case_config(case_id)
        with closing(
            UlMixCasePlan(
                config,
                ExecutionPolicy(device=device, fidelity="exact", precision="fp64"),
            )
        ) as plan:
            result = plan.run(None)
            user = result.pusch.users[user_index]
            if measurement == "cfo_hz":
                actual = float(user.receiver.trace[measurement].reshape(-1)[0].cpu())
            else:
                actual = float(
                    receiver_measurements(config.pusch[user_index], user)[measurement][
                        0, 0
                    ]
                )
            assert actual == pytest.approx(expected, rel=1e-4, abs=absolute_tolerance)
    finally:
        torch.set_num_threads(old_threads)


@pytest.mark.slow
def test_p2p_cuphy_measurements_are_stored_as_matlab_singles(tmp_path: Path) -> None:
    import h5py

    from aerial_lls.artifacts.pusch_gnb import write_pusch_gnb_core

    config = build_ulmix_case_config(9076)
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with closing(
            UlMixCasePlan(
                config,
                ExecutionPolicy(device="cpu", fidelity="exact", precision="fp64"),
            )
        ) as plan:
            result = plan.run(None)
            user = result.pusch.users[0]
            measurements = receiver_measurements(config.pusch[0], user)
            assert measurements["sinr"].dtype == np.float64
            path = write_pusch_gnb_core(tmp_path / "pusch.h5", config.pusch[0], user)
            with h5py.File(path) as artifact:
                # detPusch.m serializes these references with single(...), while
                # FAPI quantization still consumes the unrounded double values.
                for name in (
                    "reference_rssi",
                    "reference_rssi0",
                    "reference_rssiFull",
                    "reference_rsrpdB",
                    "reference_rsrpdB_ehq",
                    "reference_noiseVardB",
                    "reference_noiseVardBPerUe",
                    "reference_sinrdB",
                    "reference_sinrdB_ehq",
                    "reference_postEqNoiseVardB",
                    "reference_postEqNoiseVardBvec",
                    "reference_postEqSinrdB",
                    "reference_postEqSinrdBVec",
                ):
                    assert artifact[name].dtype == np.dtype("float32"), name
            assert measurements["sinr"].dtype == np.float64
    finally:
        torch.set_num_threads(old_threads)
