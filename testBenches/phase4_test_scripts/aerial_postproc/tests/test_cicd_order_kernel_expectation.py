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

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pandas as pd

AGGR3 = "UL Task UL AGGR 3"
AGGR3_SRS = "UL Task UL AGGR 3 SRS"
ULPIA_ORDER = "UL Task ULPI-A Order Kernel"


def load_cicd_performance_metrics_module() -> ModuleType:
    module_path = Path(__file__).resolve().parents[1] / "scripts" / "cicd" / "cicd_performance_metrics.py"
    spec = importlib.util.spec_from_file_location("cicd_performance_metrics", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module spec from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ti_rows(rows: list[tuple[str, str, int]]) -> pd.DataFrame:
    """(task, subtask, t0_timestamp) rows of a parsed TI table."""
    return pd.DataFrame(rows, columns=["task", "subtask", "t0_timestamp"])


def test_log_without_ulpia_order_kernel_expects_legacy_kernel() -> None:
    metrics = load_cicd_performance_metrics_module()
    df_ti = ti_rows([(AGGR3, "Callback PUSCH", 1)])
    assert metrics.legacy_order_kernel_expected(df_ti) is True


def test_ulpia_slot_with_pucch_expects_legacy_kernel() -> None:
    metrics = load_cicd_performance_metrics_module()
    df_ti = ti_rows([(ULPIA_ORDER, "Run", 1), (AGGR3, "Callback PUSCH", 1), (AGGR3, "Callback PUCCH", 1)])
    assert metrics.legacy_order_kernel_expected(df_ti) is True


def test_ulpia_pusch_only_slots_do_not_expect_legacy_kernel() -> None:
    metrics = load_cicd_performance_metrics_module()
    df_ti = ti_rows([(ULPIA_ORDER, "Run", 1), (AGGR3, "Callback PUSCH", 1),
                     (ULPIA_ORDER, "Run", 2), (AGGR3, "Callback PUSCH", 2)])
    assert metrics.legacy_order_kernel_expected(df_ti) is False


def test_ulpia_slot_with_srs_in_aggr3_expects_legacy_kernel() -> None:
    metrics = load_cicd_performance_metrics_module()
    df_ti = ti_rows([(ULPIA_ORDER, "Run", 1), (AGGR3, "Callback PUSCH", 1), (AGGR3, "Callback SRS", 1)])
    assert metrics.legacy_order_kernel_expected(df_ti) is True


def test_ulpia_slot_with_srs_in_srs_task_expects_legacy_kernel() -> None:
    metrics = load_cicd_performance_metrics_module()
    df_ti = ti_rows([(ULPIA_ORDER, "Run", 1), (AGGR3, "Callback PUSCH", 1), (AGGR3_SRS, "Callback SRS", 1)])
    assert metrics.legacy_order_kernel_expected(df_ti) is True


def test_srs_only_slot_does_not_expect_legacy_kernel() -> None:
    # SRS in slot 2 has no PUSCH: UL AGGR 3 does not wait for an order kernel there.
    metrics = load_cicd_performance_metrics_module()
    df_ti = ti_rows([(ULPIA_ORDER, "Run", 1), (AGGR3, "Callback PUSCH", 1), (AGGR3_SRS, "Callback SRS", 2)])
    assert metrics.legacy_order_kernel_expected(df_ti) is False
