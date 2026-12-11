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

"""Persistent MATLAB Engine subprocess for aerial_lls's Python 3.12 runtime."""

from __future__ import annotations

import argparse
import io
import json
import sys
import traceback
from pathlib import Path
from typing import Any


def _reply(payload: dict[str, Any]) -> None:
    print(json.dumps(payload), flush=True)


def _matlab_quote(value: Path | str) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def _eval_compliance_script(
    engine: Any,
    script_or_lines: Any,
    oracle_name: str,
    *,
    join_lines: bool = False,
) -> None:
    """Evaluate one authored script with the bridge's diagnostic boundary."""
    stdout = io.StringIO()
    stderr = io.StringIO()
    try:
        engine.eval(
            "\n".join(script_or_lines) if join_lines else script_or_lines,
            nargout=0,
            stdout=stdout,
            stderr=stderr,
        )
    except Exception as exc:
        details = stderr.getvalue().strip() or stdout.getvalue().strip()
        suffix = f"\nMATLAB output:\n{details}" if details else ""
        raise RuntimeError(
            f"MATLAB {oracle_name} compliance oracle failed: {exc}{suffix}"
        ) from exc


def _run_pdsch(engine: Any, request: dict[str, Any]) -> None:
    state_path = Path(request["state_path"]).resolve()
    shape_path = Path(request["shape_path"]).resolve()
    real_path = Path(request["real_path"]).resolve()
    imag_path = Path(request["imag_path"]).resolve()
    script = "\n".join(
        (
            "clear global SimCtrl SimCov;",
            f"llsState = jsondecode(fileread({_matlab_quote(state_path)}));",
            "llsPdus = llsState.pdsch.pduList;",
            "if ~iscell(llsPdus); llsPdus = reshape(num2cell(llsPdus),1,[]); end;",
            "for llsIdx = 1:numel(llsPdus);",
            "  for llsName = {'payload','DmrsSymbPos','dmrsPorts','rbBitmap'};",
            "    if isfield(llsPdus{llsIdx},llsName{1});",
            "      llsPdus{llsIdx}.(llsName{1}) = reshape(llsPdus{llsIdx}.(llsName{1}),1,[]);",
            "    end;",
            "  end;",
            "end;",
            "llsState.pdsch.pduList = llsPdus;",
            "global SimCtrl; SimCtrl = llsState.SimCtrl;",
            "llsReference = hPDSCHGen(llsState.pdsch, llsState.carrier, llsState.table);",
            f"llsFile=fopen({_matlab_quote(shape_path)},'w'); fwrite(llsFile,uint64(size(llsReference)),'uint64'); fclose(llsFile);",
            f"llsFile=fopen({_matlab_quote(real_path)},'w'); fwrite(llsFile,real(llsReference),'double'); fclose(llsFile);",
            f"llsFile=fopen({_matlab_quote(imag_path)},'w'); fwrite(llsFile,imag(llsReference),'double'); fclose(llsFile);",
            "clear llsState llsPdus llsIdx llsName llsReference llsFile;",
            "clear global SimCtrl SimCov;",
        )
    )
    _eval_compliance_script(engine, script, "hPDSCHGen")


def _run_ssb(engine: Any, request: dict[str, Any]) -> None:
    state_path = Path(request["state_path"]).resolve()
    shape_path = Path(request["shape_path"]).resolve()
    real_path = Path(request["real_path"]).resolve()
    imag_path = Path(request["imag_path"]).resolve()
    script = "\n".join(
        (
            "clear global SimCtrl SimCov;",
            f"llsState=jsondecode(fileread({_matlab_quote(state_path)}));",
            "if ~iscell(llsState.ssb.pduList); llsState.ssb.pduList={llsState.ssb.pduList}; end;",
            "llsReference=hSSBGen(llsState.ssb,llsState.carrier,llsState.ssb_type,llsState.SysPar);",
            f"llsFile=fopen({_matlab_quote(shape_path)},'w');fwrite(llsFile,uint64(size(llsReference)),'uint64');fclose(llsFile);",
            f"llsFile=fopen({_matlab_quote(real_path)},'w');fwrite(llsFile,real(llsReference),'double');fclose(llsFile);",
            f"llsFile=fopen({_matlab_quote(imag_path)},'w');fwrite(llsFile,imag(llsReference),'double');fclose(llsFile);",
            "clear llsState llsReference llsFile;clear global SimCtrl SimCov;",
        )
    )
    _eval_compliance_script(engine, script, "hSSBGen")


def _run_pdcch(engine: Any, request: dict[str, Any]) -> None:
    state_path = Path(request["state_path"]).resolve()
    shape_path = Path(request["shape_path"]).resolve()
    real_path = Path(request["real_path"]).resolve()
    imag_path = Path(request["imag_path"]).resolve()
    script = "\n".join(
        (
            "clear global SimCtrl SimCov;",
            f"llsState=jsondecode(fileread({_matlab_quote(state_path)}));",
            "llsPdcch=llsState.pdcch;",
            "if ~iscell(llsPdcch); llsPdcch=reshape(num2cell(llsPdcch),1,[]); end;",
            "for llsPduIdx=1:numel(llsPdcch);",
            "  llsDci=llsPdcch{llsPduIdx}.DCI;",
            "  if ~iscell(llsDci); llsDci=reshape(num2cell(llsDci),1,[]); end;",
            "  for llsDciIdx=1:numel(llsDci);",
            "    llsDci{llsDciIdx}.Payload=reshape(llsDci{llsDciIdx}.Payload,1,[]);",
            "  end;",
            "  llsPdcch{llsPduIdx}.DCI=llsDci;",
            "  llsPdcch{llsPduIdx}.coresetMap=reshape(llsPdcch{llsPduIdx}.coresetMap,1,[]);",
            "end;",
            "global SimCtrl;SimCtrl=llsState.SimCtrl;",
            "[~,~,llsReference]=hPDCCHGen(llsPdcch,llsState.carrier);",
            f"llsFile=fopen({_matlab_quote(shape_path)},'w');fwrite(llsFile,uint64(size(llsReference)),'uint64');fclose(llsFile);",
            f"llsFile=fopen({_matlab_quote(real_path)},'w');fwrite(llsFile,real(llsReference),'double');fclose(llsFile);",
            f"llsFile=fopen({_matlab_quote(imag_path)},'w');fwrite(llsFile,imag(llsReference),'double');fclose(llsFile);",
            "clear llsState llsPdcch llsDci llsPduIdx llsDciIdx llsReference llsFile;clear global SimCtrl SimCov;",
        )
    )
    _eval_compliance_script(engine, script, "hPDCCHGen")


def _run_csirs(engine: Any, request: dict[str, Any]) -> None:
    state_path = Path(request["state_path"]).resolve()
    shape_path = Path(request["shape_path"]).resolve()
    real_path = Path(request["real_path"]).resolve()
    imag_path = Path(request["imag_path"]).resolve()
    script = "\n".join(
        (
            "clear global SimCtrl SimCov;",
            f"llsState=jsondecode(fileread({_matlab_quote(state_path)}));",
            "llsPdus=llsState.csirs.pduList;",
            "if ~iscell(llsPdus); llsPdus=reshape(num2cell(llsPdus),1,[]); end;",
            "llsState.csirs.pduList=llsPdus;",
            "global SimCtrl;SimCtrl=llsState.SimCtrl;",
            "llsReference=hCSIRSGen(llsState.csirs,llsState.carrier,llsState.table);",
            f"llsFile=fopen({_matlab_quote(shape_path)},'w');fwrite(llsFile,uint64(size(llsReference)),'uint64');fclose(llsFile);",
            f"llsFile=fopen({_matlab_quote(real_path)},'w');fwrite(llsFile,real(llsReference),'double');fclose(llsFile);",
            f"llsFile=fopen({_matlab_quote(imag_path)},'w');fwrite(llsFile,imag(llsReference),'double');fclose(llsFile);",
            "clear llsState llsPdus llsReference llsFile;clear global SimCtrl SimCov;",
        )
    )
    _eval_compliance_script(engine, script, "hCSIRSGen")


def _run_pusch(engine: Any, request: dict[str, Any]) -> None:
    state_path = Path(request["state_path"]).resolve()
    shape_path = Path(request["shape_path"]).resolve()
    real_path = Path(request["real_path"]).resolve()
    imag_path = Path(request["imag_path"]).resolve()
    script = "\n".join(
        (
            "clear global SimCtrl SimCov;",
            f"llsState = jsondecode(fileread({_matlab_quote(state_path)}));",
            "llsState.pusch.pduList.payload = "
            "reshape(llsState.pusch.pduList.payload, 1, []);",
            "llsState.pusch.pduList.DmrsSymbPos = "
            "reshape(llsState.pusch.pduList.DmrsSymbPos, 1, []);",
            "llsState.pusch.pduList.dmrsPorts = "
            "reshape(llsState.pusch.pduList.dmrsPorts, 1, []);",
            "llsState.pusch.pduList = {llsState.pusch.pduList};",
            "global SimCtrl;",
            "SimCtrl = llsState.SimCtrl;",
            "llsReference = hPUSCHGen(llsState.pusch, "
            "llsState.carrier, llsState.table);",
            f"llsFile = fopen({_matlab_quote(shape_path)}, 'w');",
            "fwrite(llsFile, uint64(size(llsReference)), 'uint64');",
            "fclose(llsFile);",
            f"llsFile = fopen({_matlab_quote(real_path)}, 'w');",
            "fwrite(llsFile, real(llsReference), 'double');",
            "fclose(llsFile);",
            f"llsFile = fopen({_matlab_quote(imag_path)}, 'w');",
            "fwrite(llsFile, imag(llsReference), 'double');",
            "fclose(llsFile);",
            "clear llsState llsReference llsFile;",
            "clear global SimCtrl SimCov;",
        )
    )
    _eval_compliance_script(engine, script, "hPUSCHGen")


def _run_prach(engine: Any, request: dict[str, Any]) -> None:
    state_path = Path(request["state_path"]).resolve()
    shape_path = Path(request["shape_path"]).resolve()
    real_path = Path(request["real_path"]).resolve()
    imag_path = Path(request["imag_path"]).resolve()
    scalar_path = Path(request["scalar_path"]).resolve()
    script = "\n".join(
        (
            "clear global SimCtrl SimCov;",
            f"llsState = jsondecode(fileread({_matlab_quote(state_path)}));",
            "[llsReference, llsNSlot, llsLRA] = hPRACHGen("
            "llsState.prach, llsState.carrier, llsState.prachTable);",
            f"llsFile = fopen({_matlab_quote(shape_path)}, 'w');",
            "fwrite(llsFile, uint64(size(llsReference)), 'uint64');",
            "fclose(llsFile);",
            f"llsFile = fopen({_matlab_quote(real_path)}, 'w');",
            "fwrite(llsFile, real(llsReference), 'double');",
            "fclose(llsFile);",
            f"llsFile = fopen({_matlab_quote(imag_path)}, 'w');",
            "fwrite(llsFile, imag(llsReference), 'double');",
            "fclose(llsFile);",
            f"llsFile = fopen({_matlab_quote(scalar_path)}, 'w');",
            "fwrite(llsFile, double([llsNSlot, llsLRA]), 'double');",
            "fclose(llsFile);",
            "clear llsState llsReference llsNSlot llsLRA llsFile;",
            "clear global SimCtrl SimCov;",
        )
    )
    _eval_compliance_script(engine, script, "hPRACHGen")


def _run_pucch(engine: Any, request: dict[str, Any]) -> None:
    state_path = Path(request["state_path"]).resolve()
    lines = [
        "clear global SimCtrl SimCov;",
        f"llsState = jsondecode(fileread({_matlab_quote(state_path)}));",
        "for llsName = {'payload','payloadSeq1','payloadSeq2'};",
        "  if isfield(llsState.pucch.pdu,llsName{1});",
        "    llsState.pucch.pdu.(llsName{1}) = reshape(llsState.pucch.pdu.(llsName{1}), [], 1);",
        "  end;",
        "end;",
        "global SimCtrl; SimCtrl = llsState.SimCtrl;",
        "[llsData,llsDmrs] = hPUCCHGen(llsState.pucch,llsState.carrier);",
    ]
    for prefix, variable in (("data", "llsData"), ("dmrs", "llsDmrs")):
        for kind, expression, precision in (
            ("shape", f"uint64(size({variable}))", "uint64"),
            ("real", f"real({variable})", "double"),
            ("imag", f"imag({variable})", "double"),
        ):
            path = Path(request[f"{prefix}_{kind}_path"]).resolve()
            lines.extend(
                (
                    f"llsFile=fopen({_matlab_quote(path)},'w');",
                    f"fwrite(llsFile,{expression},'{precision}');",
                    "fclose(llsFile);",
                )
            )
    lines.extend(
        (
            "clear llsState llsData llsDmrs llsFile llsName;",
            "clear global SimCtrl SimCov;",
        )
    )
    _eval_compliance_script(engine, lines, "hPUCCHGen", join_lines=True)


def _run_srs(engine: Any, request: dict[str, Any]) -> None:
    state_path = Path(request["state_path"]).resolve()
    shape_path = Path(request["shape_path"]).resolve()
    real_path = Path(request["real_path"]).resolve()
    imag_path = Path(request["imag_path"]).resolve()
    lines = (
        "clear global SimCtrl SimCov;",
        f"llsState=jsondecode(fileread({_matlab_quote(state_path)}));",
        "llsReference=hSRSGen(llsState.srs,llsState.carrier);",
        f"llsFile=fopen({_matlab_quote(shape_path)},'w');fwrite(llsFile,uint64(size(llsReference)),'uint64');fclose(llsFile);",
        f"llsFile=fopen({_matlab_quote(real_path)},'w');fwrite(llsFile,real(llsReference),'double');fclose(llsFile);",
        f"llsFile=fopen({_matlab_quote(imag_path)},'w');fwrite(llsFile,imag(llsReference),'double');fclose(llsFile);",
        "clear llsState llsReference llsFile;clear global SimCtrl SimCov;",
    )
    _eval_compliance_script(engine, lines, "hSRSGen", join_lines=True)


def _validate_matlab_compliance_engine(
    matlab_refgen_root: Path, matlab_root: Path, engine: Any
) -> str:
    """Validate MATLAB release, 5G Toolbox availability and ownership of the compliance oracle functions."""
    engine.addpath(engine.genpath(str(matlab_refgen_root)), nargout=0)
    release = str(engine.version("-release"))
    if release != "2026a":
        raise RuntimeError(f"MATLAB R2026a is required, but Engine started {release}")
    if matlab_root.name != "R2026a":
        raise RuntimeError(f"MATLAB root is not R2026a: {matlab_root}")
    engine.eval("llsCompliance5gInfo = ver('5g');", nargout=0)
    toolbox_info = engine.workspace["llsCompliance5gInfo"]
    engine.eval("clear llsCompliance5gInfo", nargout=0)
    if not toolbox_info:
        raise RuntimeError("MATLAB 5G Toolbox is not installed")
    for function_name in (
        "hSSBGen",
        "hPDCCHGen",
        "hPDSCHGen",
        "hCSIRSGen",
        "hPUSCHGen",
        "hPRACHGen",
        "hPUCCHGen",
        "hSRSGen",
    ):
        resolved = Path(str(engine.which(function_name))).resolve()
        if matlab_refgen_root not in resolved.parents:
            raise RuntimeError(
                f"{function_name} resolved outside aerial_lls: {resolved}"
            )
    return release


def _serve(
    matlab_root: Path,
    matlab_refgen_root: Path,
    startup_prefdir: Path,
) -> int:
    import matlab.engine

    engine = matlab.engine.start_matlab(f"-prefdir {startup_prefdir}")
    try:
        release = _validate_matlab_compliance_engine(
            matlab_refgen_root, matlab_root, engine
        )
        _reply({"ok": True, "release": release})

        for line in sys.stdin:
            if not line.strip():
                continue
            request = json.loads(line)
            if request.get("command") == "close":
                _reply({"ok": True})
                return 0
            try:
                command = request.get("command")
                if command == "run_ssb":
                    _run_ssb(engine, request)
                elif command == "run_pdcch":
                    _run_pdcch(engine, request)
                elif command == "run_csirs":
                    _run_csirs(engine, request)
                elif command == "run_pdsch":
                    _run_pdsch(engine, request)
                elif command == "run_pusch":
                    _run_pusch(engine, request)
                elif command == "run_prach":
                    _run_prach(engine, request)
                elif command == "run_pucch":
                    _run_pucch(engine, request)
                elif command == "run_srs":
                    _run_srs(engine, request)
                else:
                    raise ValueError(f"unsupported bridge command: {request!r}")
                _reply({"ok": True})
            except Exception as exc:
                _reply(
                    {
                        "ok": False,
                        "error": str(exc),
                        "traceback": traceback.format_exc(),
                    }
                )
    finally:
        engine.quit()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--matlab-root", required=True, type=Path)
    parser.add_argument("--matlab-refgen-root", required=True, type=Path)
    parser.add_argument("--startup-prefdir", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        return _serve(
            args.matlab_root.resolve(),
            args.matlab_refgen_root.resolve(),
            args.startup_prefdir.resolve(),
        )
    except Exception as exc:
        _reply(
            {
                "ok": False,
                "error": str(exc),
                "python": sys.executable,
                "sys_path": sys.path,
                "traceback": traceback.format_exc(),
            }
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
