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


"""The explicitly retired case aliases leave canonical PUSCH APIs intact."""

import importlib

import pytest

import aerial_lls.pusch as pusch_api

_RETIREMENTS: tuple[tuple[str, str, str], ...] = (
    ("Pusch7201Plan", "PuschCasePlan", "aerial_lls.pusch.workflow"),
    ("Pusch7201Result", "PuschCaseResult", "aerial_lls.pusch.workflow"),
    ("Pusch7001Plan", "PuschPerformancePlan", "aerial_lls.pusch.performance"),
    ("Pusch7001Result", "PuschPerformanceResult", "aerial_lls.pusch.performance"),
    (
        "Pusch7001RuntimeState",
        "PuschPerformanceRuntimeState",
        "aerial_lls.pusch.performance",
    ),
    (
        "ChannelEstimate7201",
        "PuschChannelEstimate",
        "aerial_lls.pusch.channel_estimator",
    ),
    (
        "PuschChannelEstimator7201",
        "PuschChannelEstimator",
        "aerial_lls.pusch.channel_estimator",
    ),
    ("EqualizerResult7201", "PuschEqualizerResult", "aerial_lls.pusch.equalizer"),
    ("equalize_tc7201", "equalize_pusch_mmse", "aerial_lls.pusch.equalizer"),
    (
        "estimate_noise_covariance_tc7201",
        "estimate_noise_covariance_pusch_exact_tv",
        "aerial_lls.pusch.equalizer",
    ),
    (
        "run_equalizer_tc7201",
        "run_equalizer_pusch_exact_tv",
        "aerial_lls.pusch.equalizer",
    ),
    ("SoftDemapResult7201", "PuschSoftDemapResult", "aerial_lls.pusch.demapper"),
    (
        "soft_demap_tc7201",
        "soft_demap_pusch_qpsk_exact_tv",
        "aerial_lls.pusch.demapper",
    ),
    ("receive_tc7201", "receive_pusch_exact_tv", "aerial_lls.pusch.receiver"),
    (
        "receive_tc7001",
        "receive_pusch_performance_slot",
        "aerial_lls.pusch.receiver_performance",
    ),
)


@pytest.mark.parametrize(("alias", "canonical", "owner"), _RETIREMENTS)
def test_retired_case_aliases_are_absent_from_public_and_defining_modules(
    alias: str,
    canonical: str,
    owner: str,
) -> None:
    """Reject each retired alias through attribute, explicit and star imports."""
    for module_name in ("aerial_lls.pusch", owner):
        module = importlib.import_module(module_name)
        assert not hasattr(module, alias)
        assert alias not in getattr(module, "__all__", ())
        with pytest.raises(ImportError):
            exec(f"from {module_name} import {alias}", {})
        namespace = {}
        exec(f"from {module_name} import *", namespace)
        assert alias not in namespace


@pytest.mark.parametrize(("alias", "canonical", "owner"), _RETIREMENTS)
def test_canonical_targets_remain_available(
    alias: str,
    canonical: str,
    owner: str,
) -> None:
    """Retain each canonical target and its original defining-module identity."""
    module = importlib.import_module(owner)
    target = getattr(module, canonical)
    assert getattr(pusch_api, canonical) is target
    assert canonical in pusch_api.__all__
    namespace = {}
    exec(f"from {owner} import {canonical}", namespace)
    assert namespace[canonical] is target


def test_general_receiver_and_exact_tv_adapters_remain_distinct() -> None:
    """Keep the exact-TV adapters distinct from the general receiver APIs."""
    # These adapters preserve their existing argument translation and warnings.
    assert pusch_api.receive_pusch_exact_tv is not pusch_api.receive_pusch
    assert pusch_api.run_equalizer_pusch_exact_tv is not pusch_api.run_equalizer_pusch
    assert pusch_api.soft_demap_pusch_qpsk_exact_tv is not pusch_api.soft_demap_pusch
