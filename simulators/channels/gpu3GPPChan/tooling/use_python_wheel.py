#!/usr/bin/env python3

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

"""Small import/config smoke test for an installed gpu3gppchan wheel."""

from __future__ import annotations

import sys


def main() -> None:
    """Run the installed gpu3gppchan wheel import and API smoke test.

    Args:
        None.

    Returns:
        None.

    Raises:
        RuntimeError: If importing the wheel enables the GIL or expected public
            gpu3gppchan APIs are unavailable.

    Examples:
        Run the script after installing the wheel::

            python tooling/use_python_wheel.py
    """
    gil_checker = getattr(sys, "_is_gil_enabled", None)
    gil_before_import = gil_checker() if gil_checker is not None else None

    import gpu3gppchan

    gil_after_import = gil_checker() if gil_checker is not None else None
    if gil_before_import is False and gil_after_import is not False:
        raise RuntimeError("importing gpu3gppchan enabled the GIL")

    print(f"gpu3gppchan version: {gpu3gppchan.__version__}")
    print(f"extension module: {gpu3gppchan._gpu3gppchan.__file__}")
    if gil_before_import is not None:
        print(f"GIL enabled after import: {gil_after_import}")

    for exported_type in ("LinkParams", "ClusterParams"):
        if not hasattr(gpu3gppchan, exported_type):
            raise RuntimeError(f"missing gpu3gppchan export: {exported_type}")

    for method in (
        "set_los_override",
        "clear_los_override",
        "get_num_site_ut_links",
        "get_link_params_host",
        "get_cluster_params_host",
    ):
        if not hasattr(gpu3gppchan.StatisChanModel, method):
            raise RuntimeError(f"missing StatisChanModel method: {method}")

    sim_cfg = gpu3gppchan.SimConfig(
        center_freq_hz=3.5e9,
        bandwidth_hz=100e6,
        run_mode=0,
    )
    sys_cfg = gpu3gppchan.SystemLevelConfig(
        scenario=gpu3gppchan.Scenario.UMa,
        n_site=1,
        n_sector_per_site=1,
        n_ut=1,
    )
    link_cfg = gpu3gppchan.LinkLevelConfig(
        fast_fading_type=1,
        delay_profile="A",
        delay_spread=30.0,
    )

    print(f"sim center frequency: {sim_cfg.center_freq_hz:.1f} Hz")
    print(f"system topology: {sys_cfg.n_site} site, {sys_cfg.n_ut} UT")
    print(f"link fading type: {link_cfg.fast_fading_type}")
    print("system-level snapshot API: available")


if __name__ == "__main__":
    main()
