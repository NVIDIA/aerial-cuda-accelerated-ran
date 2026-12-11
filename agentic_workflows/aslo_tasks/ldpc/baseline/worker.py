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

"""Agent-driven runner for the LDPC sweep task -- two modes.

Both modes drive the eval MCP server through the SAME agent_wrappers container
pipeline used for candidate evaluations, so measurements share the agents'
runtime environment exactly (same image, GPU, libraries).

  baseline  -- call establish_baseline(): run the sweep on the pristine tree
               with each config's own flags (the forced `-a 103` index here)
               and write baseline_ref.json. With --freeze, promote it to
               eval/baseline_ref.json as the official reference that
               run_evaluation scores candidates against.

  profile   -- call run_evaluation() + run_measurement_only() +
               run_nsys_profile() (+ run_ncu_profile() with --ncu) +
               run_cuda_disasm() (+ run_ncu_source() with --ncu-source) +
               run_on_gpu() + get_metric_info(): score/profile a candidate
               against the already-frozen baseline, exercising every
               worker-facing eval MCP tool.

The two modes share all container/agent plumbing; they differ only in which MCP
tool(s) are called, the env vars passed, and post-run handling.

Prerequisites:
    - ASLO_ROOT exported, pointing at an ASLO checkout (the directory that
      contains mcp_utils/)
    - pip install -e "./external/agent_wrappers[mcp]" from that ASLO root
      (or use the ASLO root .venv; run_baseline.sh / run_profile.sh activate it)
    - Docker with nvidia-container-toolkit
    - agent_ldpc image built via docker/build_agent_container.sh
    - A token file for the backend, named with --claude-token-file or
      --codex-token-file (see "Credentials" in the ASLO README). The
      agent_wrappers host-tier check runs before any container starts.

Usage:
    python3 worker.py baseline [--label L] --claude-token-file PATH [--backend claude|codex]
                                       [--model M] [--timeout S] [--freeze]
    python3 worker.py profile  [--label L] --claude-token-file PATH [--patch F] [--config-id ID]
                                       [--ncu [--ncu-kernels SUBSTRS]] [--ncu-source]
                                       [--cuda-disasm-source NAME]
                                       [--backend claude|codex] [--model M] [--timeout S]
    (with --backend codex, --codex-token-file PATH instead)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from types import FrameType

from agent_wrappers import (
    CheckTier,
    TokenFileError,
    check_config,
    create_agent,
    create_container,
    remove_container,
)

_SCRIPT_DIR = Path(__file__).resolve().parent
_EVAL_DIR = (_SCRIPT_DIR / ".." / "eval").resolve()

# The aslo framework code (mcp_utils/) lives in a separate ASLO checkout, not in
# this SDK tree, so it is not located by a fixed relative path.
# Require ASLO_ROOT to point at the framework repo -- the directory that directly
# contains mcp_utils/ (e.g. export ASLO_ROOT=/path/to/aslo).
_aslo_root_env = os.environ.get("ASLO_ROOT")
if not _aslo_root_env:
    raise SystemExit(
        "ASLO_ROOT is not set.\n"
        "Point it at the aslo framework repo (the directory that contains "
        "mcp_utils/), e.g.:\n"
        "    export ASLO_ROOT=/path/to/aslo"
    )
_ASLO_ROOT = Path(_aslo_root_env).expanduser().resolve()
_MCP_UTILS_DIR = _ASLO_ROOT / "mcp_utils"
if not _MCP_UTILS_DIR.is_dir():
    raise SystemExit(
        f"ASLO_ROOT={_ASLO_ROOT} does not contain mcp_utils/ "
        f"(looked for {_MCP_UTILS_DIR}).\n"
        "Set ASLO_ROOT to the aslo framework repo that contains mcp_utils/."
    )
_IMAGE = "agent_ldpc"
_OFFICIAL_REF = _EVAL_DIR / "baseline_ref.json"

_MODEL_DEFAULTS: dict[str, dict] = {
    "claude": {"backend": "claude", "name": "claude-opus-5-5", "effort": "xhigh"},
    "codex": {"backend": "codex", "name": "gpt-6-astra", "effort": "xhigh"},
}

_MCP_JSON = json.dumps(
    {"mcpServers": {"tools": {"command": "python3",
                              "args": ["/workspace/eval/mcp_server.py"]}}},
    indent=2,
)

# Profile mode's run_on_gpu smoke test: replay the operating-point timing
# command run_evaluation just logged to /workspace/ldpc_cmds.log, so it runs the
# real benchmark through the GPU lock without duplicating any sweep config here.
# Written as a script so the agent only has to transcribe a trivial command.
_GPU_SMOKE_SCRIPT = """\
#!/bin/sh
set -e
cmd=$(grep -m1 '\\[timing ' /workspace/ldpc_cmds.log | sed 's/^[^]]*\\] //')
[ -n "$cmd" ] || { echo "no timing command in /workspace/ldpc_cmds.log" >&2; exit 1; }
echo "+ $cmd"
eval "$cmd"
"""
_GPU_SMOKE_COMMAND = "sh /workspace/gpu_smoke.sh"

_active_container: str | None = None


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _cleanup_handler(signum: int, _frame: FrameType | None) -> None:
    if _active_container:
        remove_container(_active_container)
    sys.exit(1)


def _log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _check_docker() -> None:
    if subprocess.run(["docker", "info"], capture_output=True, timeout=10).returncode != 0:
        print("ERROR: Docker daemon not running.", file=sys.stderr)
        sys.exit(1)
    if subprocess.run(["docker", "image", "inspect", _IMAGE],
                      capture_output=True, timeout=10).returncode != 0:
        print(f"ERROR: Docker image '{_IMAGE}' not found.\n"
              f"  Build it: docker/build_agent_container.sh <path_to_cubb_sdk>",
              file=sys.stderr)
        sys.exit(1)


def _preflight(agent_cfg: dict) -> list[str]:
    """Run agent_wrappers' host-tier readiness check; return fatal problems.

    A token-file problem's remedy names the library's config key, so it is
    replaced with ASLO's.
    """
    result = check_config(agent_cfg, tier=CheckTier.HOST)
    model = agent_cfg["model"]
    path = model.get("token_file")
    return [
        f"{p.message}. Put a valid token in {path}, then run the same command again."
        if p.kind == "token_file" else str(p)
        for p in result.problems
    ]


# A line that only opens or closes a Markdown code block: ``` or ```text.
_FENCE_LINE = re.compile(r"```[\w.+-]*")


def _split_sections(raw: str, headers: dict[str, str]) -> dict[str, str]:
    """Split agent output on '=== SECTION ===' header lines, dropping code-fence lines."""
    sections: dict[str, str] = {}
    key, buf = None, []
    for line in raw.splitlines():
        s = line.strip()
        if s in headers:
            if key:
                sections[key] = "\n".join(buf).strip()
            key, buf = headers[s], []
        elif key is not None and not _FENCE_LINE.fullmatch(s):
            buf.append(line)
    if key:
        sections[key] = "\n".join(buf).strip()
    return sections


# ---------------------------------------------------------------------------
# Mode specs: each mode supplies a prompt, env vars, section headers, and a
# post-run hook. Everything else (container, agent lifecycle) is shared.
# ---------------------------------------------------------------------------

def _baseline_spec(args, output_dir: Path) -> dict:
    prompt = f"""\
You have MCP tools. Execute these steps in order, exactly once each:
1. Call establish_baseline().
2. Call get_metric_info().
In your final message, paste each tool's result field verbatim under these exact headers.
Plain text only: no code fences, no Markdown, and nothing before the first header.
=== BASELINE ===
<result>
=== METRIC_INFO ===
<result>"""
    return {
        "name_prefix": "workspace_baseline",
        "patch_container_path": "",
        "system_prompt": prompt,
        "env_vars": {
            "SERIALIZE_EVALUATION": "true",
            # eval/ is mounted read-only; write the ref to the writable mount.
            "LDPC_BASELINE_REF": "/workspace/baseline_ref.json",
            "LDPC_RESULTS_DIR": "/workspace/sweep_results",
        },
        "headers": {"=== BASELINE ===": "baseline", "=== METRIC_INFO ===": "metric_info"},
        "post": _baseline_post,
    }


def _baseline_post(args, output_dir: Path, sections: dict[str, str], elapsed: float) -> bool:
    baseline_text = sections.get("baseline", "")
    ok = baseline_text.startswith("SUCCESS")
    produced = output_dir / "baseline_ref.json"
    frozen_line = ""
    if ok and produced.exists() and args.freeze:
        shutil.copy2(produced, _OFFICIAL_REF)
        frozen_line = f"FROZEN as official baseline: {_OFFICIAL_REF}\n"
        _log(f"FROZEN as official baseline: {_OFFICIAL_REF}")
    elif ok and produced.exists():
        _log(f"Not frozen. Inspect {produced} (and {output_dir/'sweep_results'}), "
             f"then re-run with --freeze to make it official.")

    _write(output_dir / "summary.txt",
           f"Establish baseline: {'SUCCESS' if ok else 'FAILURE'}\n"
           f"Elapsed: {elapsed:.0f}s\n"
           f"Produced ref: {produced if produced.exists() else '(missing)'}\n"
           f"{frozen_line}\n{baseline_text}\n")

    if not ok:
        _log("Baseline establishment FAILED. See run.log / summary.txt.")
        return False
    if not produced.exists():
        _log(f"ERROR: baseline_ref.json not produced at {produced}")
        return False
    _log(f"Baseline measured: {produced}")
    return True


def _profile_spec(args, output_dir: Path) -> dict:
    patch_container_path = ""
    if args.patch_file:
        patch_container_path = "/workspace/patch.diff"

    eval_parts, common_parts = [], []
    if patch_container_path:
        eval_parts.append(f'patch_path="{patch_container_path}"')
        common_parts.append(f'patch_path="{patch_container_path}"')
    if args.config_id:
        common_parts.append(f'config_id="{args.config_id}"')
    eval_call = "run_evaluation(" + ", ".join(eval_parts) + ")"
    measure_call = "run_measurement_only(" + ", ".join(eval_parts) + ")"
    nsys_call = "run_nsys_profile(" + ", ".join(common_parts) + ")"

    # Default sweep exercises every worker-facing eval MCP tool:
    # run_evaluation, run_measurement_only, run_nsys_profile, (optional
    # run_ncu_profile), run_cuda_disasm, (optional run_ncu_source), run_on_gpu,
    # and get_metric_info.
    steps = [f"Call {eval_call}.",
             f"Call {measure_call}.",
             f"Call {nsys_call}."]
    headers = {"=== EVAL ===": "eval", "=== MEASUREMENT ===": "measurement",
               "=== NSYS ===": "nsys", "=== METRIC_INFO ===": "metric_info"}
    body = ["=== EVAL ===", "<result>", "=== MEASUREMENT ===", "<result>",
            "=== NSYS ===", "<result>"]

    if args.ncu:
        # Kernel filter: explicit substrings, else every kernel defined in the
        # --cuda-disasm-source .cu (derived by the tool from its object).
        if args.ncu_kernels:
            ncu_parts = list(common_parts) + [f'kernels="{args.ncu_kernels}"']
        else:
            ncu_parts = list(common_parts) + [f'source="{args.cuda_disasm_source}"']
        ncu_call = "run_ncu_profile(" + ", ".join(ncu_parts) + ")"
        steps.append(f"Call {ncu_call}.")
        headers["=== NCU ==="] = "ncu"
        body += ["=== NCU ===", "<result>"]

    # run_cuda_disasm takes (patch_path, source, mode) -- no config_id -- so it
    # is built independently of common_parts.
    disasm_parts = []
    if patch_container_path:
        disasm_parts.append(f'patch_path="{patch_container_path}"')
    if args.cuda_disasm_source:
        disasm_parts.append(f'source="{args.cuda_disasm_source}"')
    disasm_call = "run_cuda_disasm(" + ", ".join(disasm_parts) + ")"
    steps.append(f"Call {disasm_call}.")
    headers["=== CUDA_DISASM ==="] = "cuda_disasm"
    body += ["=== CUDA_DISASM ===", "<result>"]

    # run_ncu_source is GPU-locked (an extra ncu sampling pass), so it is opt-in
    # like run_ncu_profile. It takes the same source basename as run_cuda_disasm.
    if args.ncu_source:
        ns_parts = []
        if patch_container_path:
            ns_parts.append(f'patch_path="{patch_container_path}"')
        if args.cuda_disasm_source:
            ns_parts.append(f'source="{args.cuda_disasm_source}"')
        if args.config_id:
            ns_parts.append(f'config_id="{args.config_id}"')
        ns_call = "run_ncu_source(" + ", ".join(ns_parts) + ")"
        steps.append(f"Call {ns_call}.")
        headers["=== NCU_SOURCE ==="] = "ncu_source"
        body += ["=== NCU_SOURCE ===", "<result>"]

    # After the ncu steps on purpose: ncu runs the benchmark as root, so this
    # also checks run_on_gpu clears the root-owned decoder log first.
    steps.append(f'Call run_on_gpu(command="{_GPU_SMOKE_COMMAND}").')
    headers["=== RUN_ON_GPU ==="] = "run_on_gpu"
    body += ["=== RUN_ON_GPU ===", "<result>"]

    steps.append("Call get_metric_info().")
    body += ["=== METRIC_INFO ===", "<result>"]

    numbered_steps = [f"{i}. {s}" for i, s in enumerate(steps, 1)]
    prompt = ("You have MCP tools. Execute these steps in order, exactly once each:\n"
              + "\n".join(numbered_steps)
              + "\nIn your final message, paste each tool's result field verbatim "
                "under these exact headers.\nPlain text only: no code fences, no Markdown, "
                "and nothing before the first header.\n" + "\n".join(body))
    return {
        "name_prefix": "workspace_profile",
        "patch_container_path": patch_container_path,
        "system_prompt": prompt,
        "env_vars": {"SERIALIZE_EVALUATION": "true"},
        "headers": headers,
        "post": _profile_post,
    }


def _run_on_gpu_ok(text: str) -> bool:
    """Whether run_on_gpu ran the smoke command to a zero exit and returned the
    benchmark's BLER line (i.e. the output limit kept it)."""
    return (re.search(r"^\s*EXIT 0\s*$", text, re.M) is not None
            and "block error rate (BLER)" in text)


def _section_ok(text: str) -> bool:
    """Whether a tool's section is non-empty and has no FAILURE line. GPU-locked
    tools put a timing prefix first, so the marker can be on a later line."""
    return bool(text) and re.search(r"^FAILURE\b", text, re.MULTILINE) is None


def _profile_post(args, output_dir: Path, sections: dict[str, str], elapsed: float) -> bool:
    for key, fname in [("eval", "eval.txt"), ("measurement", "measurement.txt"),
                       ("nsys", "nsys.txt"), ("ncu", "ncu.txt"),
                       ("cuda_disasm", "cuda_disasm.txt"),
                       ("ncu_source", "ncu_source.txt"),
                       ("run_on_gpu", "run_on_gpu.txt"),
                       ("metric_info", "metric_info.json")]:
        if sections.get(key):
            _write(output_dir / fname, sections[key])
    eval_ok = sections.get("eval", "").startswith("SUCCESS")
    # Every step _profile_spec asked for must succeed, as in the PUSCH/PDSCH
    # runners, so the exit status covers the whole profile, not just the eval.
    # run_measurement_only reports errors as "MEASUREMENT_ERROR,", not FAILURE.
    tools = {"run_on_gpu": _run_on_gpu_ok(sections.get("run_on_gpu", "")),
             "measurement": sections.get("measurement", "").startswith("MEASUREMENT,")}
    requested = ["nsys", "cuda_disasm", "metric_info"]
    if args.ncu:
        requested.append("ncu")
    if args.ncu_source:
        requested.append("ncu_source")
    for key in requested:
        tools[key] = _section_ok(sections.get(key, ""))
    all_ok = eval_ok and all(tools.values())
    _write(output_dir / "summary.txt",
           f"Eval: {'SUCCESS' if eval_ok else 'FAILURE'}\n"
           + "".join(f"{key}: {'OK' if ok else 'FAILED'}\n" for key, ok in tools.items())
           + f"Overall: {'ALL PASSED' if all_ok else 'FAILURES DETECTED'}\n"
           f"Elapsed: {elapsed:.0f}s\n\n"
           f"{sections.get('eval','')}\n")
    failed = [key for key, ok in tools.items() if not ok]
    _log(f"Eval {'SUCCESS' if eval_ok else 'FAILURE'}; "
         + (f"failed: {', '.join(failed)}" if failed else "all requested tools OK"))
    return all_ok


_MODE_SPECS = {"baseline": _baseline_spec, "profile": _profile_spec}


# ---------------------------------------------------------------------------
# Arg parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Agent-driven baseline/profile runner for the LDPC sweep task.")
    sub = p.add_subparsers(dest="mode", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--label",
                        help="Optional run label, the output directory under "
                             "baseline/runs/ (default: <mode>_<backend>_<timestamp>)")
    common.add_argument("--backend", choices=["claude", "codex"], default="claude")
    common.add_argument("--model", help="Override default model name")
    common.add_argument("--timeout", type=int, default=None)
    for backend in ("claude", "codex"):
        common.add_argument(f"--{backend}-token-file", metavar="PATH",
                            help=f"File holding the {backend} token (for --backend {backend})")

    b = sub.add_parser("baseline", parents=[common],
                       help="Establish the pristine baseline (establish_baseline()).")
    b.add_argument("--freeze", action="store_true",
                   help="Promote the result to eval/baseline_ref.json (official baseline).")

    pr = sub.add_parser("profile", parents=[common],
                        help="Score/profile a candidate through every "
                             "worker-facing eval MCP tool.")
    pr.add_argument("--patch", dest="patch_file", default=None,
                    help="Optional .patch to git apply before building.")
    pr.add_argument("--config-id", dest="config_id", default="",
                    help="Sweep config id to nsys/ncu-profile (default: first).")
    pr.add_argument("--ncu", action="store_true",
                    help="Also run Nsight Compute (run_ncu_profile) after nsys. "
                         "Heavy: replays kernels, adds minutes to the run.")
    pr.add_argument("--ncu-kernels", dest="ncu_kernels", default="",
                    help="Comma-separated kernel name substrings for ncu. If "
                         "omitted with --ncu, ncu profiles every kernel defined "
                         "in --cuda-disasm-source (run_ncu_profile source=...).")
    pr.add_argument("--ncu-source", dest="ncu_source", action="store_true",
                    help="Also run run_ncu_source (per-instruction warp-stall "
                         "sampling fused with source lines) on "
                         "--cuda-disasm-source. GPU-locked: adds an ncu sampling "
                         "pass + a line-info recompile.")
    pr.add_argument("--cuda-disasm-source", dest="cuda_disasm_source",
                    default="ldpc2_algo103",
                    help="Kernel .cu basename passed as `source` to "
                         "run_cuda_disasm and run_ncu_source, and to "
                         "run_ncu_profile when --ncu-kernels is not given.")
    args = p.parse_args()
    if not getattr(args, f"{args.backend}_token_file"):
        p.error(f"--{args.backend}-token-file is required")
    return args


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    global _active_container
    args = parse_args()
    if args.mode == "baseline":
        default_timeout = 3600
    else:
        # ncu replays/samples kernels (NCU_TIMEOUT up to 1800s each); give the
        # ncu-using runs extra headroom.
        heavy = getattr(args, "ncu", False) or getattr(args, "ncu_source", False)
        default_timeout = 5400 if heavy else 2400
    timeout = args.timeout if args.timeout is not None else default_timeout

    if not args.label:
        args.label = f"{args.mode}_{args.backend}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    output_dir = _SCRIPT_DIR / "runs" / args.label
    if output_dir.exists():
        print(f"ERROR: Output directory already exists: {output_dir}\n"
              f"Choose a new label or remove it first.", file=sys.stderr)
        sys.exit(1)

    _check_docker()

    # Profile mode: validate the patch before doing anything expensive.
    patch_host_path: Path | None = None
    if args.mode == "profile" and args.patch_file:
        patch_host_path = Path(args.patch_file).resolve()
        if not patch_host_path.is_file():
            print(f"ERROR: Patch file not found: {patch_host_path}", file=sys.stderr)
            sys.exit(1)

    model_block = dict(_MODEL_DEFAULTS[args.backend])
    if args.model:
        model_block["name"] = args.model
    token_file = getattr(args, f"{args.backend}_token_file")
    model_block["token_file"] = str(Path(token_file).expanduser().absolute())

    output_dir.mkdir(parents=True)
    coord_dir = output_dir / ".coordination"
    coord_dir.mkdir(exist_ok=True)
    (output_dir / "mcp.json").write_text(_MCP_JSON, encoding="utf-8")
    if args.mode == "profile":
        (output_dir / "gpu_smoke.sh").write_text(_GPU_SMOKE_SCRIPT, encoding="utf-8")

    spec = _MODE_SPECS[args.mode](args, output_dir)
    if patch_host_path:
        shutil.copy2(patch_host_path, output_dir / "patch.diff")

    container_section = {
        "image": _IMAGE, "memory": "64g", "pids_limit": 4096, "gpu": True,
        "workdir": "/workspace",
        "mounts": [
            {"host": str(output_dir), "container": "/workspace", "mode": "rw"},
            {"host": str(_EVAL_DIR), "container": "/workspace/eval", "mode": "ro"},
            {"host": str(coord_dir), "container": "/coordination", "mode": "rw"},
            {"host": str(_MCP_UTILS_DIR), "container": "/workspace/mcp_utils", "mode": "ro"},
        ],
    }

    # create_container / create_agent validate the config themselves.
    agent_cfg = {
        "model": {**model_block, "access_level": "full"},
        "label": args.label,
        "log_dir": str(output_dir),
        "timeout": timeout,
        "verbose": True,
        "system_prompt": spec["system_prompt"],
        "mcp_config_path": "/workspace/mcp.json",
        "container": container_section,
    }

    problems = _preflight(agent_cfg)
    if problems:
        print("ERROR: agent_wrappers preflight failed:\n  "
              + "\n  ".join(problems), file=sys.stderr)
        shutil.rmtree(output_dir, ignore_errors=True)
        sys.exit(1)

    signal.signal(signal.SIGINT, _cleanup_handler)
    signal.signal(signal.SIGTERM, _cleanup_handler)

    start = time.time()
    _log(f"=== LDPC {args.mode}: {args.label} ({args.backend}/{model_block['name']}) ===")
    if args.mode == "baseline":
        _log(f"freeze={args.freeze}")
    _log(f"Output: {output_dir}")

    ctr = None
    try:
        _log("Creating container...")
        try:
            ctr = create_container(agent_cfg, name=f"{spec['name_prefix']}_{args.label}",
                                   env_vars=spec["env_vars"])
        except FileNotFoundError as exc:
            # A file the launch needs is missing, such as a credential.
            print(f"ERROR: {exc}", file=sys.stderr)
            sys.exit(1)
        _active_container = ctr.name
        _log("Creating agent...")
        try:
            agent = create_agent(agent_cfg, container=ctr)
            _log("Sending prompt...")
            agent.send_message("Engage.", tag="PROMPT")
        except TokenFileError as exc:
            # The launch reads the token file, which the host check only
            # looked at; reported as the host check reports it.
            print(f"ERROR: {exc.issue.message}. Put a valid token in "
                  f"{agent_cfg['model']['token_file']}, then run the same command again.",
                  file=sys.stderr)
            shutil.rmtree(output_dir, ignore_errors=True)
            sys.exit(1)
        _log("Waiting for agent...")
        agent.wait()
        elapsed = time.time() - start

        raw = agent.result or ""
        _write(output_dir / "run.log", raw)
        if agent.timed_out:
            _log(f"ERROR: Agent timed out after {timeout}s")
            sys.exit(1)
        if agent.returncode != 0:
            _log(f"ERROR: Agent failed (rc={agent.returncode})")
            sys.exit(1)

        sections = _split_sections(raw, spec["headers"])
        ok = spec["post"](args, output_dir, sections, elapsed)
        _log(f"Done in {elapsed:.0f}s")
        sys.exit(0 if ok else 1)
    finally:
        if ctr:
            _log("Removing container...")
            remove_container(ctr.name)
            _active_container = None


if __name__ == "__main__":
    main()
