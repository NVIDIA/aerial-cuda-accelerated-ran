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

"""Agent-based baseline runner for the in-place PDSCH CPU setup task (hybrid).

Drives eval + nsys + ncu + perf profiling through the full agent_wrappers
pipeline: Docker container provisioning, CLI agent launch, and MCP stdio
transport.  This task exposes both GPU profiling (nsys, ncu) and CPU
profiling (perf) tools.

Prerequisites:
    - ``pip install -e "./external/agent_wrappers[mcp]"`` from the ASLO root
      (or use the ASLO root .venv, which run_profile.sh activates)
    - Docker with nvidia-container-toolkit
    - ``agent_pdsch_cpu_setup`` image built via agentic_workflows/aslo_tasks/pdsch_cpu_setup/docker/build_agent_container.sh
    - Without --provider, a token file for the backend, named with
      --claude-token-file or --codex-token-file (see "Credentials" in the ASLO
      README)
    - ``ASLO_ROOT`` set to the ASLO checkout that provides mcp_utils/

Usage:
    ASLO_ROOT=/path/to/aslo python3 profile_worker.py [--label <label>] [--patch <file>] \\
        --backend claude|codex [--model <name>] [--provider <name>] [--timeout <seconds>] \\
        [--claude-token-file <path>] [--codex-token-file <path>]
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
    check_config,
    create_agent,
    create_container,
    remove_container,
)

_SCRIPT_DIR = Path(__file__).resolve().parent
_EVAL_DIR = (_SCRIPT_DIR / ".." / "eval").resolve()
_TASK_CONFIG = (_SCRIPT_DIR / ".." / "task_config.json").resolve()
_IMAGE = "agent_pdsch_cpu_setup"


def _task_focus_default() -> str:
    """Read FOCUS_PATTERNS from the task's commented JSON config."""
    match = re.search(
        r'"FOCUS_PATTERNS"\s*:\s*"([^"]+)"',
        _TASK_CONFIG.read_text(encoding="utf-8"),
    )
    return match.group(1).strip() if match else "103"


_FOCUS_PATTERNS = os.getenv("FOCUS_PATTERNS", "").strip() or _task_focus_default()
_FOCUS_FIRST = _FOCUS_PATTERNS.split(",")[0].strip()
_PATTERN = {"103": "103_a", "79": "79_a"}.get(_FOCUS_FIRST, _FOCUS_FIRST)

_MODEL_DEFAULTS: dict[str, dict] = {
    "claude": {"backend": "claude", "name": "claude-opus-5-5", "effort": "xhigh"},
    "codex": {"backend": "codex", "name": "gpt-6-astra", "effort": "xhigh"},
}

# Every run calls run_ncu_profile (up to NCU_TIMEOUT) and the nsys and perf
# tools, so use ldpc's timeout for ncu profile runs.
_DEFAULT_TIMEOUT = 5400

_MCP_JSON = json.dumps(
    {
        "mcpServers": {
            "tools": {
                "command": "python3",
                "args": ["/workspace/eval/mcp_server.py"],
            }
        }
    },
    indent=2,
)


def _make_system_prompt(patch_path: str = "") -> str:
    patch_arg = f', patch_path="{patch_path}"' if patch_path else ""
    return f"""\
You have MCP tools. Execute these steps strictly one at a time, in order.
Issue exactly one tool call per turn, and wait for its result before making
the next call. Never batch or parallelize tool calls, even though they are
independent: concurrent calls contend for the same CPU and GPU and corrupt
the measurements.
1. Call run_evaluation({patch_arg.lstrip(", ")}).
2. Call run_nsys_profile(pattern="{_PATTERN}"{patch_arg}).
3. Call run_ncu_profile(pattern="{_PATTERN}"{patch_arg}).
4. Call run_perf_profile(pattern="{_PATTERN}"{patch_arg}).
5. Call run_perf_hotspots(pattern="{_PATTERN}"{patch_arg}).
6. Call run_perf_cache_misses(pattern="{_PATTERN}"{patch_arg}).
7. Choose one symbol to annotate from the full hotspots report written by
   step 5 (/workspace/perf_cycles_u_{_PATTERN}.txt), not just the inline
   excerpt. Pick the highest-overhead named function on the PDSCH CPU setup
   path, even if its overhead is small. Setup-path functions include
   cuphySetupPdschTx and named cuPHY or PdschTx setup, update, configuration,
   or parameter-preparation helpers, such as names containing Setup, setup,
   expandParameters, prepare, or update. Any setup-path function beats a
   higher-ranked function that is not on the setup path.
   These do not count as setup-path functions: benchmark correctness or
   output-validation code such as refCheck*, generic type-conversion or math
   helpers such as __float2half, HDF5 or test-vector loading, and libc or
   CUDA driver internals. Skip raw hexadecimal addresses, [unknown] entries,
   kernel symbols, @plt stubs, and stripped shared-library entries such as
   unresolved libcuda addresses.
   Only if no setup-path function appears anywhere in the report, fall back
   to the highest-overhead named, annotatable cuPHY or application function
   that is not excluded above.
   Call run_perf_annotate(pattern="{_PATTERN}",
   symbol="<that function name>"{patch_arg}), passing the symbol exactly as
   the report prints it.
8. Call get_metric_info().
In your final message, paste each tool's result field verbatim under these exact headers.
Plain text only: no code fences, no Markdown, and nothing before the first header.
=== EVAL ===
<result>
=== NSYS ===
<result>
=== NCU ===
<result>
=== PERF_STAT ===
<result>
=== PERF_HOTSPOTS ===
<result>
=== PERF_CACHE_MISSES ===
<result>
=== PERF_ANNOTATE ===
<result>
=== METRIC_INFO ===
<result>"""


_active_container: str | None = None


def _cleanup_handler(signum: int, _frame: FrameType | None) -> None:
    if _active_container:
        remove_container(_active_container)
    sys.exit(1)


def _log(msg: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _resolve_mcp_utils_dir() -> Path:
    """Locate ASLO's mcp_utils/, which is mounted into the agent container.

    This task ships inside the cuBB SDK tree rather than the ASLO checkout, so
    the directory cannot be found by walking up from this file. ASLO_ROOT must
    name the ASLO clone that supplies it.
    """
    aslo_root = os.getenv("ASLO_ROOT", "").strip()
    if not aslo_root:
        print(
            "ERROR: ASLO_ROOT is not set. Point it at the ASLO checkout that "
            "provides mcp_utils/, e.g. ASLO_ROOT=/path/to/aslo.",
            file=sys.stderr,
        )
        sys.exit(1)
    mcp_utils_dir = (Path(aslo_root) / "mcp_utils").resolve()
    if not mcp_utils_dir.is_dir():
        print(
            f"ERROR: mcp_utils/ not found under ASLO_ROOT: {mcp_utils_dir}",
            file=sys.stderr,
        )
        sys.exit(1)
    return mcp_utils_dir


# ---- Preflight ----

# ---- Result parsing ----

_SECTION_HEADERS = {
    "=== EVAL ===": "eval",
    "=== NSYS ===": "nsys",
    "=== NCU ===": "ncu",
    "=== PERF_STAT ===": "perf_stat",
    "=== PERF_HOTSPOTS ===": "perf_hotspots",
    "=== PERF_CACHE_MISSES ===": "perf_cache_misses",
    "=== PERF_ANNOTATE ===": "perf_annotate",
    "=== METRIC_INFO ===": "metric_info",
}


# A line that only opens or closes a Markdown code block: ``` or ```text.
_FENCE_LINE = re.compile(r"```[\w.+-]*")


def _split_sections(raw: str) -> dict[str, str]:
    """Split agent output on === SECTION === headers, dropping code-fence lines."""
    sections: dict[str, str] = {}
    current_key: str | None = None
    current_lines: list[str] = []

    for line in raw.splitlines():
        stripped = line.strip()
        if stripped in _SECTION_HEADERS:
            if current_key:
                sections[current_key] = "\n".join(current_lines).strip()
            current_key = _SECTION_HEADERS[stripped]
            current_lines = []
        elif current_key is not None and not _FENCE_LINE.fullmatch(stripped):
            current_lines.append(line)

    if current_key:
        sections[current_key] = "\n".join(current_lines).strip()

    return sections


def _section_ok(text: str) -> bool:
    """Return whether a profiling section is non-empty and has no failure marker.

    GPU-locked tools prepend a timing line before their result, so FAILURE may
    appear at the start of a later line rather than at the start of the section.
    """
    if not text:
        return False
    return re.search(r"^FAILURE\b", text, re.MULTILINE) is None


def _parse_eval_metric(eval_text: str) -> tuple[bool, float]:
    """Extract success and total_us from eval output."""
    first_line = eval_text.split("\n")[0] if eval_text else ""
    if not first_line.startswith("SUCCESS"):
        return False, 0.0

    try:
        total_us = float(first_line.split(",")[1].strip())
    except (IndexError, ValueError):
        return False, 0.0

    return True, total_us


def _write_results(
    output_dir: Path,
    sections: dict[str, str],
    eval_ok: bool,
    total_us: float,
    elapsed: float,
    backend: str,
    model: str,
    cost_usd: float | None,
    duration_ms: int | None,
) -> bool:
    """Write output files and summary."""
    eval_text = sections.get("eval", "")
    nsys_text = sections.get("nsys", "")
    ncu_text = sections.get("ncu", "")
    perf_stat_text = sections.get("perf_stat", "")
    hotspots_text = sections.get("perf_hotspots", "")
    cache_text = sections.get("perf_cache_misses", "")
    annotate_text = sections.get("perf_annotate", "")
    metric_text = sections.get("metric_info", "")

    nsys_ok = _section_ok(nsys_text)
    ncu_ok = _section_ok(ncu_text)
    perf_stat_ok = _section_ok(perf_stat_text)
    hotspots_ok = _section_ok(hotspots_text)
    cache_ok = _section_ok(cache_text)
    annotate_ok = _section_ok(annotate_text)
    metric_ok = bool(metric_text)

    if eval_text:
        _write(output_dir / "eval.txt", f"--- Run 1 ---\n{eval_text}\n")
        _write(output_dir / "eval" / "run_01" / "result.txt", eval_text)

    if nsys_text:
        _write(output_dir / "nsys" / f"{_PATTERN}_summary.txt", nsys_text)
    if ncu_text:
        _write(output_dir / "ncu" / f"{_PATTERN}_summary.txt", ncu_text)
    if perf_stat_text:
        _write(output_dir / "perf" / f"stat_{_PATTERN}.txt", perf_stat_text)
    if hotspots_text:
        _write(output_dir / "perf" / f"hotspots_{_PATTERN}.txt", hotspots_text)
    if cache_text:
        _write(output_dir / "perf" / f"cache_{_PATTERN}.txt", cache_text)
    if annotate_text:
        _write(output_dir / "perf" / f"annotate_{_PATTERN}.txt", annotate_text)
    if metric_text:
        _write(output_dir / "metric_info.json", metric_text)

    lines = [
        f"Profile run: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Total elapsed: {elapsed:.0f}s ({elapsed / 60:.1f}m)",
        f"Backend: {backend} ({model})",
        f"Pattern: {_PATTERN}",
    ]
    if duration_ms is not None:
        lines.append(f"Agent duration: {duration_ms}ms")
    if cost_usd is not None:
        lines.append(f"Agent cost: ${cost_usd:.4f}")
    lines.append("")

    status = "SUCCESS" if eval_ok else "FAILURE"
    lines.append(f"Eval: {status} (1/1 runs passed)" if eval_ok else f"Eval: {status}")
    lines.append(f"  Total mean: {total_us:.2f} us")
    lines.append("")
    lines.append(f"nsys:              {'SUCCESS' if nsys_ok else 'FAILED'}")
    lines.append(f"ncu:               {'SUCCESS' if ncu_ok else 'FAILED'}")
    lines.append(f"Perf stat:         {'SUCCESS' if perf_stat_ok else 'FAILED'}")
    lines.append(f"Perf hotspots:     {'SUCCESS' if hotspots_ok else 'FAILED'}")
    lines.append(f"Perf cache misses: {'SUCCESS' if cache_ok else 'FAILED'}")
    lines.append(f"Perf annotate:     {'SUCCESS' if annotate_ok else 'FAILED'}")
    lines.append(f"Metric info:       {'SUCCESS' if metric_ok else 'FAILED'}")
    lines.append("")

    all_ok = (eval_ok and nsys_ok and ncu_ok and perf_stat_ok
              and hotspots_ok and cache_ok and annotate_ok and metric_ok)
    lines.append(f"Overall: {'ALL PASSED' if all_ok else 'FAILURES DETECTED'}")

    _write(output_dir / "summary.txt", "\n".join(lines) + "\n")
    return all_ok


# ---- Main ----

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run baseline eval+profile through the agent workflow.",
    )
    p.add_argument(
        "--label",
        help="Optional run label (default: <pattern>_<backend>_<timestamp>)",
    )
    p.add_argument(
        "--patch", dest="patch_file", default=None,
        help="Optional .patch file to apply before profiling",
    )
    p.add_argument(
        "--backend", choices=["claude", "codex"], default="claude",
        help="Agent backend (default: claude)",
    )
    p.add_argument("--model", help="Override default model name")
    p.add_argument("--provider", help="Route through a configured provider")
    for backend in ("claude", "codex"):
        p.add_argument(f"--{backend}-token-file", metavar="PATH",
                       help=f"File holding the {backend} token, without --provider")
    p.add_argument(
        "--timeout", type=int, default=_DEFAULT_TIMEOUT,
        help=f"Agent timeout in seconds (default: {_DEFAULT_TIMEOUT})",
    )
    args = p.parse_args()
    if args.provider and not args.model:
        p.error("--provider requires an explicit --model")
    if not args.provider and not getattr(args, f"{args.backend}_token_file"):
        p.error(f"--{args.backend}-token-file is required without --provider")
    if not args.label:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.label = f"{_FOCUS_FIRST}_{args.backend}_{timestamp}"
    return args


def main() -> None:
    global _active_container
    args = parse_args()

    output_dir = _SCRIPT_DIR / "runs" / args.label

    if output_dir.exists():
        print(
            f"ERROR: Output directory already exists: {output_dir}\n"
            f"Remove it first or choose a different label.",
            file=sys.stderr,
        )
        sys.exit(1)

    # -- Patch handling --
    patch_container_path = ""
    patch_host_path: Path | None = None
    if args.patch_file:
        patch_host_path = Path(args.patch_file).resolve()
        if not patch_host_path.is_file():
            print(f"ERROR: Patch file not found: {patch_host_path}", file=sys.stderr)
            sys.exit(1)
        patch_container_path = "/workspace/patch.diff"

    # -- Model config --
    model_block = dict(_MODEL_DEFAULTS[args.backend])
    if args.model:
        model_block["name"] = args.model
    if args.provider:
        model_block["provider"] = args.provider
    else:
        token_file = getattr(args, f"{args.backend}_token_file")
        model_block["token_file"] = str(Path(token_file).expanduser().absolute())

    preflight_config = {
        "model": {**model_block, "access_level": "full"},
        "container": {"image": _IMAGE},
    }
    def problem_text(problem) -> str:
        # A token-file problem's remedy names the library's config key.
        if problem.kind != "token_file":
            return str(problem)
        path = model_block["token_file"]
        return (f"{problem.message}. Put a valid token in {path}, then run the "
                "same command again.")

    config_check = check_config(preflight_config, tier=CheckTier.CONFIG)
    if not config_check.ok:
        print("ERROR: Agent config validation failed:", file=sys.stderr)
        for problem in config_check.problems:
            print(f"  {problem_text(problem)}", file=sys.stderr)
        sys.exit(1)

    preflight = check_config(preflight_config, tier=CheckTier.LIVE)
    if not preflight.ok:
        print("ERROR: Agent preflight failed:", file=sys.stderr)
        for problem in preflight.problems:
            print(f"  {problem_text(problem)}", file=sys.stderr)
        sys.exit(1)

    # -- Prepare host workspace --
    output_dir.mkdir(parents=True)
    for subdir in ["eval/run_01", "nsys", "ncu", "perf", "mcp_utils"]:
        (output_dir / subdir).mkdir(parents=True, exist_ok=True)

    coord_dir = output_dir / ".coordination"
    coord_dir.mkdir(exist_ok=True)

    if patch_host_path:
        shutil.copy2(patch_host_path, output_dir / "patch.diff")

    system_prompt = _make_system_prompt(patch_container_path)
    (output_dir / "mcp.json").write_text(_MCP_JSON, encoding="utf-8")

    # -- Agent config --
    _MCP_UTILS_DIR = _resolve_mcp_utils_dir()
    container_section = {
        "image": _IMAGE,
        "memory": "64g",
        "pids_limit": 4096,
        "gpu": True,
        "workdir": "/workspace",
        "mounts": [
            {"host": str(output_dir), "container": "/workspace", "mode": "rw"},
            {"host": str(_EVAL_DIR), "container": "/workspace/eval", "mode": "ro"},
            {"host": str(coord_dir), "container": "/coordination", "mode": "rw"},
            {"host": str(_MCP_UTILS_DIR), "container": "/workspace/mcp_utils", "mode": "ro"},
        ],
    }

    agent_cfg = {
        "model": {**model_block, "access_level": "full"},
        "label": args.label,
        "log_dir": str(output_dir),
        "timeout": args.timeout,
        "verbose": True,
        "system_prompt": system_prompt,
        "mcp_config_path": "/workspace/mcp.json",
        "container": container_section,
    }

    container_name = f"workspace_baseline_{args.label}"
    env_vars = {
        "SERIALIZE_EVALUATION": "true",
        "FOCUS_PATTERNS": _FOCUS_PATTERNS,
    }

    # -- Run --
    signal.signal(signal.SIGINT, _cleanup_handler)
    signal.signal(signal.SIGTERM, _cleanup_handler)

    start_time = time.time()
    _log(f"=== Agent baseline: {args.label} ===")
    _log(f"Backend:  {args.backend} ({model_block['name']})")
    _log(f"Pattern:  {_PATTERN}")
    _log(f"Eval scope (FOCUS_PATTERNS): {_FOCUS_PATTERNS}")
    if patch_host_path:
        _log(f"Patch:    {patch_host_path}")
    _log(f"Output:   {output_dir}")
    _log(f"Timeout:  {args.timeout}s")

    ctr = None
    try:
        _log("Creating container...")
        ctr = create_container(agent_cfg, name=container_name, env_vars=env_vars)
        _active_container = ctr.name

        _log("Creating agent...")
        agent = create_agent(agent_cfg, container=ctr)

        _log("Sending prompt...")
        agent.send_message("Engage.", tag="PROMPT")

        _log("Waiting for agent...")
        agent.wait()

        elapsed = time.time() - start_time

        if agent.timed_out:
            _log(f"ERROR: Agent timed out after {args.timeout}s")
            _write(output_dir / "run.log", agent.result or "(no output)")
            sys.exit(1)

        if agent.returncode != 0:
            stderr_snip = (agent.stderr or "")[:500]
            _log(f"ERROR: Agent failed (rc={agent.returncode}, stderr={stderr_snip})")
            _write(output_dir / "run.log", agent.result or "(no output)")
            sys.exit(1)

        raw = agent.result or ""
        _write(output_dir / "run.log", raw)

        # -- Parse and write results --
        sections = _split_sections(raw)

        if not sections.get("eval"):
            _log("WARNING: Could not parse agent output into sections.")
            _log("Full output saved to run.log. Check journal.txt for details.")
            _write(
                output_dir / "summary.txt",
                f"PARSE FAILURE: Agent output did not contain expected headers.\n"
                f"See run.log and journal.txt for raw output.\n"
                f"Elapsed: {elapsed:.0f}s\n",
            )
            sys.exit(1)

        eval_ok, total_us = _parse_eval_metric(sections["eval"])

        all_ok = _write_results(
            output_dir,
            sections,
            eval_ok,
            total_us,
            elapsed,
            args.backend,
            model_block["name"],
            agent.cost_usd,
            agent.duration_ms,
        )

        _log(f"Done in {elapsed:.0f}s -- "
             f"{'ALL PASSED' if all_ok else 'FAILURES DETECTED'}")
        _log(f"Results: {output_dir}")
        _log(f"Summary: {output_dir / 'summary.txt'}")

        sys.exit(0 if all_ok else 1)

    except FileNotFoundError as e:
        _log(f"ERROR: {e}")
        sys.exit(1)
    except subprocess.CalledProcessError as e:
        _log(f"ERROR: Docker command failed: {e}")
        sys.exit(1)
    finally:
        if ctr:
            _log("Removing container...")
            remove_container(ctr.name)
            _active_container = None


if __name__ == "__main__":
    main()
