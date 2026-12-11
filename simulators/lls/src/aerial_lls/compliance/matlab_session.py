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

"""Persistent MATLAB R2026a Engine session for aerial_lls compliance oracles."""

from __future__ import annotations

import atexit
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

DEFAULT_MATLAB_ROOT = Path("/usr/local/MATLAB/R2026a")
DEFAULT_MATLAB_ENGINE_PYTHON = (
    Path(__file__).resolve().parents[3] / ".venv-matlab-r2026a" / "bin" / "python"
)
MATLAB_REFGEN_ROOT = Path(__file__).resolve().parent / "matlab_refgen"
_SHARED_SESSION: "Matlab5GToolboxSession | None" = None


class MatlabComplianceError(RuntimeError):
    """Raised when an explicitly requested MATLAB compliance run cannot execute."""


class Matlab5GToolboxSession:
    """Own one persistent MATLAB Engine bridge for waveform compliance cases."""

    def __init__(
        self,
        *,
        matlab_root: Path | str | None = None,
        matlab_refgen_root: Path | str = MATLAB_REFGEN_ROOT,
        engine_python: Path | str | None = None,
    ) -> None:
        configured_root = matlab_root or DEFAULT_MATLAB_ROOT
        self.matlab_root = Path(configured_root).resolve()
        self.matlab_refgen_root = Path(matlab_refgen_root).resolve()
        configured_python = engine_python or DEFAULT_MATLAB_ENGINE_PYTHON
        self.engine_python = Path(configured_python).expanduser()
        if not self.engine_python.is_absolute():
            self.engine_python = Path.cwd() / self.engine_python
        self._bridge: subprocess.Popen[str] | None = None
        self._startup_directory: TemporaryDirectory[str] | None = None
        self.matlab_release = ""

    def __enter__(self) -> "Matlab5GToolboxSession":
        self.start()
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()

    @property
    def running(self) -> bool:
        return self._bridge is not None and self._bridge.poll() is None

    def start(self) -> None:
        if self.running:
            return
        if self._bridge is not None:
            self.close()
        if not self.matlab_root.is_dir():
            raise MatlabComplianceError(
                f"MATLAB root does not exist: {self.matlab_root}"
            )
        missing = [
            name
            for name in (
                "hSSBGen.m",
                "hPDCCHGen.m",
                "hPDSCHGen.m",
                "hCSIRSGen.m",
                "hPUSCHGen.m",
                "hPRACHGen.m",
                "hPUCCHGen.m",
                "hSRSGen.m",
            )
            if not (self.matlab_refgen_root / name).is_file()
        ]
        if missing:
            raise MatlabComplianceError(
                "aerial_lls MATLAB refGen copy is incomplete: " + ", ".join(missing)
            )
        if not self.engine_python.is_file():
            raise MatlabComplianceError(
                "MATLAB R2026a Engine bridge Python does not exist: "
                f"{self.engine_python}. Create aerial_lls/.venv-matlab-r2026a with "
                "Python 3.12 and install the R2026a MATLAB Engine package."
            )

        helper = Path(__file__).resolve().with_name("matlab_engine_bridge.py")
        startup_directory = TemporaryDirectory(
            prefix=f"lls_matlab_engine_{os.getpid()}_"
        )
        startup_root = Path(startup_directory.name)
        runtime_temp = startup_root / "tmp"
        preference_root = startup_root / "preferences"
        runtime_temp.mkdir()
        preference_root.mkdir()
        environment = os.environ.copy()
        environment.update(
            {
                "PYTHONUNBUFFERED": "1",
                # MATLAB Engine startup creates local transport and preference
                # state.  Give every worker a private namespace so independent
                # bridges can start concurrently without racing shared files.
                "TMPDIR": str(runtime_temp),
                "TMP": str(runtime_temp),
                "TEMP": str(runtime_temp),
                "MATLAB_PREFDIR": str(preference_root),
            }
        )
        bridge: subprocess.Popen[str] | None = None
        try:
            bridge = subprocess.Popen(
                [
                    str(self.engine_python),
                    str(helper),
                    "--matlab-root",
                    str(self.matlab_root),
                    "--matlab-refgen-root",
                    str(self.matlab_refgen_root),
                    "--startup-prefdir",
                    str(preference_root),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                env=environment,
            )
            self._bridge = bridge
            self._startup_directory = startup_directory
            response = self._read_response(bridge)
        except Exception:
            self._bridge = None
            self._startup_directory = None
            if bridge is not None and bridge.poll() is None:
                bridge.terminate()
                bridge.wait()
            startup_directory.cleanup()
            raise
        if not response.get("ok"):
            self._bridge = None
            self._startup_directory = None
            try:
                bridge.wait(timeout=10)
            except subprocess.TimeoutExpired:
                bridge.kill()
                bridge.wait()
            finally:
                startup_directory.cleanup()
            raise MatlabComplianceError(
                "failed to initialize aerial_lls MATLAB R2026a Engine bridge: "
                + str(response.get("error", "unknown error"))
                + f" (python={response.get('python', self.engine_python)}, "
                + f"sys_path={response.get('sys_path', 'unavailable')})"
            )
        self.matlab_release = str(response["release"])

    def close(self) -> None:
        bridge, self._bridge = self._bridge, None
        startup_directory, self._startup_directory = (
            self._startup_directory,
            None,
        )
        self.matlab_release = ""
        if bridge is None:
            if startup_directory is not None:
                startup_directory.cleanup()
            return
        try:
            if bridge.poll() is None:
                try:
                    self._request({"command": "close"}, bridge=bridge)
                except Exception:
                    bridge.terminate()
            try:
                bridge.wait(timeout=10)
            except subprocess.TimeoutExpired:
                bridge.kill()
                bridge.wait()
        finally:
            if startup_directory is not None:
                startup_directory.cleanup()

    def _run_waveform(
        self,
        state: dict[str, object],
        *,
        command: str,
        oracle_name: str,
        temp_prefix: str,
    ) -> np.ndarray:
        """Exchange one waveform through this session's existing bridge."""

        self.start()
        with TemporaryDirectory(prefix=temp_prefix) as directory:
            root = Path(directory)
            state_path = root / "state.json"
            shape_path = root / "shape.bin"
            real_path = root / "real.bin"
            imag_path = root / "imag.bin"
            state_path.write_text(json.dumps(state), encoding="utf-8")
            self._request(
                {
                    "command": command,
                    "state_path": str(state_path),
                    "shape_path": str(shape_path),
                    "real_path": str(real_path),
                    "imag_path": str(imag_path),
                }
            )
            shape = tuple(
                int(value) for value in np.fromfile(shape_path, dtype=np.uint64)
            )
            real = np.fromfile(real_path, dtype=np.float64)
            imag = np.fromfile(imag_path, dtype=np.float64)
            if real.size != imag.size or real.size != int(np.prod(shape)):
                raise MatlabComplianceError(
                    f"MATLAB {oracle_name} returned an invalid waveform"
                )
            return (real + 1j * imag).reshape(shape, order="F")

    def run_pusch(self, state: dict[str, object]) -> np.ndarray:
        """Run hPUSCHGen while reusing the session's MATLAB Engine process."""

        return self._run_waveform(
            state,
            command="run_pusch",
            oracle_name="hPUSCHGen",
            temp_prefix="lls_hpuschgen_",
        )

    def run_pdsch(self, state: dict[str, object]) -> np.ndarray:
        """Run hPDSCHGen while reusing the session's MATLAB Engine process."""

        return self._run_waveform(
            state,
            command="run_pdsch",
            oracle_name="hPDSCHGen",
            temp_prefix="lls_hpdschgen_",
        )

    def run_ssb(self, state: dict[str, object]) -> np.ndarray:
        """Run hSSBGen while reusing the session's MATLAB Engine process."""

        return self._run_waveform(
            state,
            command="run_ssb",
            oracle_name="hSSBGen",
            temp_prefix="lls_hssbgen_",
        )

    def run_pdcch(self, state: dict[str, object]) -> np.ndarray:
        """Run hPDCCHGen while reusing the persistent Engine process."""

        return self._run_waveform(
            state,
            command="run_pdcch",
            oracle_name="hPDCCHGen",
            temp_prefix="lls_hpdcchgen_",
        )

    def run_csirs(self, state: dict[str, object]) -> np.ndarray:
        """Run hCSIRSGen while reusing the persistent Engine process."""

        return self._run_waveform(
            state,
            command="run_csirs",
            oracle_name="hCSIRSGen",
            temp_prefix="lls_hcsirsgen_",
        )

    def run_prach(self, state: dict[str, object]) -> tuple[np.ndarray, int, int]:
        """Run hPRACHGen while reusing the session's MATLAB Engine process."""

        self.start()
        with TemporaryDirectory(prefix="lls_hprachgen_") as directory:
            root = Path(directory)
            state_path = root / "state.json"
            shape_path = root / "shape.bin"
            real_path = root / "real.bin"
            imag_path = root / "imag.bin"
            scalar_path = root / "scalars.bin"
            state_path.write_text(json.dumps(state), encoding="utf-8")
            self._request(
                {
                    "command": "run_prach",
                    "state_path": str(state_path),
                    "shape_path": str(shape_path),
                    "real_path": str(real_path),
                    "imag_path": str(imag_path),
                    "scalar_path": str(scalar_path),
                }
            )
            shape = tuple(
                int(value) for value in np.fromfile(shape_path, dtype=np.uint64)
            )
            real = np.fromfile(real_path, dtype=np.float64)
            imag = np.fromfile(imag_path, dtype=np.float64)
            scalars = np.fromfile(scalar_path, dtype=np.float64)
            if (
                real.size != imag.size
                or real.size != int(np.prod(shape))
                or scalars.size != 2
            ):
                raise MatlabComplianceError(
                    "MATLAB hPRACHGen returned an invalid waveform"
                )
            reference = (real + 1j * imag).reshape(shape, order="F")
            return reference, int(scalars[0]), int(scalars[1])

    def run_pucch(self, state: dict[str, object]) -> tuple[np.ndarray, np.ndarray]:
        """Run hPUCCHGen while retaining the persistent Engine process."""

        self.start()
        with TemporaryDirectory(prefix="lls_hpucchgen_") as directory:
            root = Path(directory)
            state_path = root / "state.json"
            state_path.write_text(json.dumps(state), encoding="utf-8")
            paths = {
                name: root / name
                for name in (
                    "data_shape.bin",
                    "data_real.bin",
                    "data_imag.bin",
                    "dmrs_shape.bin",
                    "dmrs_real.bin",
                    "dmrs_imag.bin",
                )
            }
            self._request(
                {
                    "command": "run_pucch",
                    "state_path": str(state_path),
                    **{name[:-4] + "_path": str(path) for name, path in paths.items()},
                }
            )
            output = []
            for prefix in ("data", "dmrs"):
                shape = tuple(
                    int(value)
                    for value in np.fromfile(
                        paths[f"{prefix}_shape.bin"], dtype=np.uint64
                    )
                )
                real = np.fromfile(paths[f"{prefix}_real.bin"], dtype=np.float64)
                imag = np.fromfile(paths[f"{prefix}_imag.bin"], dtype=np.float64)
                if real.size != imag.size or real.size != int(np.prod(shape)):
                    raise MatlabComplianceError(
                        f"MATLAB hPUCCHGen returned invalid {prefix} symbols"
                    )
                output.append((real + 1j * imag).reshape(shape, order="F"))
            return output[0], output[1]

    def run_srs(self, state: dict[str, object]) -> np.ndarray:
        """Run hSRSGen while retaining the persistent Engine process."""

        return self._run_waveform(
            state,
            command="run_srs",
            oracle_name="hSRSGen",
            temp_prefix="lls_hsrsgen_",
        )

    def _request(
        self,
        request: dict[str, Any],
        *,
        bridge: subprocess.Popen[str] | None = None,
    ) -> dict[str, Any]:
        process = bridge or self._bridge
        if process is None or process.stdin is None:
            raise MatlabComplianceError("MATLAB compliance bridge is not running")
        try:
            process.stdin.write(json.dumps(request) + "\n")
            process.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise MatlabComplianceError(
                "MATLAB compliance bridge exited while accepting a request"
            ) from exc
        response = self._read_response(process)
        if not response.get("ok"):
            raise MatlabComplianceError(str(response.get("error", "unknown error")))
        return response

    @staticmethod
    def _read_response(process: subprocess.Popen[str]) -> dict[str, Any]:
        if process.stdout is None:
            raise MatlabComplianceError("MATLAB compliance bridge has no stdout")
        line = process.stdout.readline()
        if not line:
            details = process.stderr.read().strip() if process.stderr else ""
            suffix = f"\nBridge stderr:\n{details}" if details else ""
            raise MatlabComplianceError(
                f"MATLAB compliance bridge exited unexpectedly{suffix}"
            )
        try:
            return json.loads(line)
        except json.JSONDecodeError as exc:
            raise MatlabComplianceError(
                f"invalid MATLAB compliance bridge response: {line.rstrip()}"
            ) from exc


def shared_matlab_session() -> Matlab5GToolboxSession:
    """Reuse one Engine per process; worker processes own separate sessions."""

    global _SHARED_SESSION
    if _SHARED_SESSION is None:
        _SHARED_SESSION = Matlab5GToolboxSession()
        _SHARED_SESSION.start()
    return _SHARED_SESSION


def close_shared_matlab_session() -> None:
    global _SHARED_SESSION
    session, _SHARED_SESSION = _SHARED_SESSION, None
    if session is not None:
        session.close()


atexit.register(close_shared_matlab_session)
