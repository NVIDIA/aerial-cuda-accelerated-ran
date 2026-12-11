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

import io
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import aerial_lls.compliance.matlab_session as matlab_session


class _FakeSession:
    instances: list["_FakeSession"] = []

    def __init__(self) -> None:
        self.start_count = 0
        self.close_count = 0
        self.instances.append(self)

    def start(self) -> None:
        self.start_count += 1

    def close(self) -> None:
        self.close_count += 1


def test_shared_matlab_session_reuses_one_engine_bridge(monkeypatch) -> None:
    matlab_session.close_shared_matlab_session()
    _FakeSession.instances.clear()
    monkeypatch.setattr(matlab_session, "Matlab5GToolboxSession", _FakeSession)

    first = matlab_session.shared_matlab_session()
    second = matlab_session.shared_matlab_session()

    assert first is second
    assert len(_FakeSession.instances) == 1
    assert first.start_count == 1

    matlab_session.close_shared_matlab_session()
    assert first.close_count == 1


def test_default_engine_python_is_owned_by_project() -> None:
    path = matlab_session.DEFAULT_MATLAB_ENGINE_PYTHON

    assert path.parts[-3:] == (".venv-matlab-r2026a", "bin", "python")
    assert path.parents[2] == Path(matlab_session.__file__).resolve().parents[3]


def test_session_uses_packaged_matlab_reference_generators() -> None:
    session = matlab_session.Matlab5GToolboxSession()
    expected = Path(matlab_session.__file__).resolve().with_name("matlab_refgen")

    assert session.matlab_refgen_root == expected
    assert (expected / "hSSBGen.m").is_file()
    assert (expected / "hPUSCHGen.m").is_file()


def test_setup_replaces_disposable_matlab_engine_paths() -> None:
    setup = (
        Path(matlab_session.__file__).resolve().parents[3]
        / "tools"
        / "setup_matlab_engine_venv.sh"
    ).read_text()

    assert "2c${MATLAB_ROOT}/bin/glnxa64" in setup
    assert (
        "3c${MATLAB_ROOT}/extern/engines/python/dist/matlab/engine/glnxa64"
    ) in setup
    assert "4c${MATLAB_ROOT}/extern/bin/glnxa64" in setup
    assert setup.index("sed -i") < setup.index("-c 'import matlab.engine'")


def test_engine_bridge_startups_are_concurrent_and_isolated(
    monkeypatch, tmp_path: Path
) -> None:
    matlab_root = tmp_path / "R2026a"
    matlab_root.mkdir()
    refgen_root = tmp_path / "refgen"
    refgen_root.mkdir()
    for name in (
        "hSSBGen.m",
        "hPDCCHGen.m",
        "hPDSCHGen.m",
        "hCSIRSGen.m",
        "hPUSCHGen.m",
        "hPRACHGen.m",
        "hPUCCHGen.m",
        "hSRSGen.m",
    ):
        (refgen_root / name).touch()
    engine_python = tmp_path / "python"
    engine_python.touch()

    barrier = threading.Barrier(2)
    launches: list[tuple[list[str], dict[str, str]]] = []

    class FakeBridge:
        def __init__(self) -> None:
            self.stdin = io.StringIO()
            self.stdout = io.StringIO(
                '{"ok": true, "release": "2026a"}\n{"ok": true}\n'
            )
            self.stderr = io.StringIO()
            self.returncode = None

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            self.returncode = 0
            return 0

        def terminate(self) -> None:
            self.returncode = -15

        def kill(self) -> None:
            self.returncode = -9

    def fake_popen(command, **kwargs):
        launches.append((list(command), dict(kwargs["env"])))
        barrier.wait(timeout=2)
        return FakeBridge()

    monkeypatch.setattr(matlab_session.subprocess, "Popen", fake_popen)
    sessions = tuple(
        matlab_session.Matlab5GToolboxSession(
            matlab_root=matlab_root,
            matlab_refgen_root=refgen_root,
            engine_python=engine_python,
        )
        for _ in range(2)
    )

    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(lambda session: session.start(), sessions))

    assert len(launches) == 2
    temp_roots = {Path(environment["TMPDIR"]).parent for _, environment in launches}
    preference_roots = {
        Path(environment["MATLAB_PREFDIR"]).parent for _, environment in launches
    }
    assert len(temp_roots) == 2
    assert preference_roots == temp_roots
    for command, environment in launches:
        temp_path = Path(environment["TMPDIR"])
        preference_path = Path(environment["MATLAB_PREFDIR"])
        assert environment["TMP"] == str(temp_path)
        assert environment["TEMP"] == str(temp_path)
        assert temp_path.is_dir()
        assert preference_path.is_dir()
        assert command[command.index("--startup-prefdir") + 1] == str(preference_path)

    for session in sessions:
        session.close()
    assert all(not root.exists() for root in temp_roots)
