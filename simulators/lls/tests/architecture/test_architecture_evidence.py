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

"""Current architecture checks are independent of dated scientific evidence."""

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

from tests._paths import PROJECT_ROOT


@pytest.fixture
def reaudit_generator() -> ModuleType:
    path = PROJECT_ROOT / "tools/generate_architecture_reaudit_manifest.py"
    spec = importlib.util.spec_from_file_location("current_reaudit_generator", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_current_inventory_registers_every_channel_in_the_common_session() -> None:
    from aerial_lls.runtime import ChannelWorkflowDriver, ExecutionPolicy
    from aerial_lls.sim import SimulationSession
    from aerial_lls.sim.drivers.derived import BfwWorkflowDriver
    from aerial_lls.sim.drivers.downlink import DOWNLINK_DRIVER_TYPES
    from aerial_lls.sim.drivers.registry import create_composite_driver
    from aerial_lls.sim.drivers.uplink import UPLINK_DRIVER_TYPES
    from aerial_lls.sim.runsim.executor import RunSimWorkflowDriver
    from aerial_lls.sim.session.executor import SlotExecutor

    drivers = {
        channel: driver_type()
        for channel, driver_type in {
            **DOWNLINK_DRIVER_TYPES,
            **UPLINK_DRIVER_TYPES,
        }.items()
    }
    drivers.update(
        bfw=BfwWorkflowDriver(),
        dlmix=create_composite_driver("dlmix"),
        runsim=RunSimWorkflowDriver(),
    )
    assert set(drivers) == {
        "ssb",
        "pdcch",
        "pdsch",
        "csirs",
        "prach",
        "pucch",
        "pusch",
        "srs",
        "bfw",
        "dlmix",
        "ulmix",
        "runsim",
    }
    for channel, driver in drivers.items():
        assert isinstance(driver, ChannelWorkflowDriver), channel
        assert driver.channel == channel
    with SimulationSession(
        ExecutionPolicy(device="cpu"),
        channel_drivers=[
            driver for channel, driver in drivers.items() if channel != "pusch"
        ],
        rng_shadow_validation=False,
    ) as session:
        assert isinstance(session._slot_executor, SlotExecutor)
        assert set(session._drivers) == set(drivers)


def test_current_public_owners_bind_to_live_implementation_types() -> None:
    from aerial_lls import execution, observation
    from aerial_lls.runtime import ExecutionPolicy
    from aerial_lls.runtime.completion import CompletionToken
    from aerial_lls.runtime.observation_pipeline import AcceptedResultPipeline
    from aerial_lls.sim.result import AcceptedResult
    from aerial_lls.sim.session import SimulationSession
    from aerial_lls.sim.session.executor import SlotExecutor

    assert execution.SimulationSession is SimulationSession
    assert execution.SlotExecutor is SlotExecutor
    assert execution.CompletionToken is CompletionToken
    assert execution.SlotExecutionResult is AcceptedResult
    assert observation.AcceptedResultPipeline is AcceptedResultPipeline
    result = execution.SlotExecutionResult(0, 0, 1, ())
    assert isinstance(result, AcceptedResult)
    with execution.SimulationSession(
        ExecutionPolicy(device="cpu"), rng_shadow_validation=False
    ) as session:
        token = session.device_runtime.completion_token()
        assert isinstance(token, execution.CompletionToken)
        assert token.state == "complete"


def test_fresh_digest_detects_content_and_path_changes(
    reaudit_generator: ModuleType, tmp_path: Path
) -> None:
    source = tmp_path / "src"
    source.mkdir()
    path = source / "sample.py"
    path.write_text("value = 1\n")
    output = tmp_path / "evidence.json"
    original, count = reaudit_generator._tree_digest(tmp_path, output)
    assert count == 1
    assert reaudit_generator._tree_digest(tmp_path, output) == (original, count)
    path.write_text("value = 2\n")
    changed, changed_count = reaudit_generator._tree_digest(tmp_path, output)
    assert changed != original and changed_count == count
    path.rename(source / "renamed.py")
    renamed, renamed_count = reaudit_generator._tree_digest(tmp_path, output)
    assert renamed != changed and renamed_count == count


def test_fresh_digest_excludes_its_output_and_generated_caches(
    reaudit_generator: ModuleType, tmp_path: Path
) -> None:
    source = tmp_path / "src"
    source.mkdir()
    (source / "sample.py").write_text("value = 1\n")
    output = source / "evidence.json"
    original = reaudit_generator._tree_digest(tmp_path, output)
    output.write_text("historical evidence is separate\n")
    cache = source / "__pycache__"
    cache.mkdir()
    (cache / "sample.pyc").write_bytes(b"synthetic cache")
    assert reaudit_generator._tree_digest(tmp_path, output) == original
    (source / "second.py").write_text("value = 2\n")
    digest, count = reaudit_generator._tree_digest(tmp_path, output)
    assert digest != original[0] and count == original[1] + 1
