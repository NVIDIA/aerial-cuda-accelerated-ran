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

"""Copy a CICD run's report.html into cubb-capacity-pages and optionally push."""

from __future__ import annotations

import argparse
import datetime as dt
import html
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path
from urllib.parse import quote

TITLE_PATTERN = re.compile(r"<title>(.*?)</title>", re.DOTALL)
CASE_ID_PATTERN = re.compile(r"^[0-9]{5}$")
RUN_ID_PATTERN = re.compile(r"^[0-9]{8}(?:_[0-9]{6})?$")
FREQUENCY_PATTERN = re.compile(r"^[0-9]+MHz$")
INDEX_CSS = (
    "body{font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;"
    "margin:0;background:#f5f6f7;color:#1c1e21}"
    "main{max-width:900px;margin:0 auto;padding:32px 20px 48px}"
    "h1{color:#76b900;font-size:24px;margin:0 0 4px}h2{font-size:17px;margin:28px 0 10px}"
    "p.note{color:#606770;font-size:13px;margin:0 0 8px}"
    "table{width:100%;border-collapse:collapse;background:#fff;border:1px solid #e5e7eb;"
    "border-radius:7px;overflow:hidden}"
    "th,td{text-align:left;font-size:14px;padding:9px 12px;border-bottom:1px solid #eef0f2}"
    "th{background:#fafbfc;color:#606770;font-weight:600}tr:last-child td{border-bottom:none}"
    "a{color:#1f6feb;text-decoration:none}a:hover{text-decoration:underline}"
)


def _git(pages_root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(pages_root), *args],
        check=True,
        capture_output=True,
        text=True,
    )


def _commit_and_push(pages_root: Path, paths: Iterable[Path], message: str) -> None:
    """Commit the given paths on the current branch and push, skipping a no-op."""
    tracked = [str(path.relative_to(pages_root)) for path in paths]
    _git(pages_root, "add", *tracked)
    if not _git(pages_root, "status", "--porcelain", *tracked).stdout.strip():
        return
    _git(pages_root, "commit", "--only", "-m", message, "--", *tracked)
    _git(pages_root, "push", "origin", "HEAD")


def _report_config(report: Path, case_id: str) -> str:
    """Configuration name from the report <title>, without its redundant case prefix."""
    match = TITLE_PATTERN.search(report.read_text(errors="replace")[:4096])
    if not match:
        return ""
    title = " ".join(match.group(1).split())
    return re.sub(rf"^Case\s+{re.escape(case_id)}\s*[—:-]\s*", "", title)


def _run_timestamp(run_id: str) -> str:
    """Human-readable run time, or the raw id when it is not <date>_<time>."""
    try:
        stamp = dt.datetime.strptime(run_id, "%Y%m%d_%H%M%S" if "_" in run_id else "%Y%m%d")
    except ValueError:
        return run_id
    return stamp.strftime("%Y-%m-%d %H:%M:%S")


def _href(*parts: str) -> str:
    """URL-encode path segments and HTML-escape the quoted attribute value."""
    path = "/".join(quote(part, safe="") for part in parts) + "/"
    return html.escape(path, quote=True)


def _case_id_from_results(run_dir: Path) -> str:
    """Read the 5-digit case id from results.log (`case: 80033`)."""
    results = run_dir / "results.log"
    if not results.is_file():
        raise FileNotFoundError(f"missing required artifact: {results}")
    for line in results.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("case:"):
            case_id = line.split(":", 1)[1].strip()
            if not CASE_ID_PATTERN.fullmatch(case_id):
                raise ValueError(f"invalid case id in {results}: {case_id!r}")
            return case_id
    raise ValueError(f"no 'case:' field in {results}")


def _run_id(run_dir: Path) -> str:
    """Require a date or date/time run directory name."""
    run_id = run_dir.name
    if not RUN_ID_PATTERN.fullmatch(run_id):
        raise ValueError(f"run directory must be YYYYMMDD or YYYYMMDD_HHMMSS: {run_dir}")
    try:
        dt.datetime.strptime(run_id, "%Y%m%d_%H%M%S" if "_" in run_id else "%Y%m%d")
    except ValueError as error:
        raise ValueError(f"run directory must be YYYYMMDD or YYYYMMDD_HHMMSS: {run_dir}") from error
    return run_id


def _publish_ids(run_dir: Path) -> tuple[str, str]:
    """Case id from results.log; run id from the directory name.

    The parent directory, if it looks like a case id, must match results.log so a
    copied tree such as /tmp/<run_id> cannot publish under the wrong case.
    """
    case_id = _case_id_from_results(run_dir)
    run_id = _run_id(run_dir)
    parent = (run_dir.parent.parent.name if FREQUENCY_PATTERN.fullmatch(run_dir.parent.name)
              else run_dir.parent.name)
    if CASE_ID_PATTERN.fullmatch(parent) and parent != case_id:
        raise ValueError(
            f"path case {parent} does not match results.log case {case_id}: {run_dir}"
        )
    return case_id, run_id


def write_root_index(pages_root: Path) -> Path:
    """Render public/index.html listing every published public/<case>/<frequency>MHz/<run>/index.html."""
    public = pages_root / "public"
    reports = sorted([*public.glob("*/*/index.html"),
                      *public.glob("*/*MHz/*/index.html")],
                     key=lambda path: (path.parent.name, str(path)), reverse=True)
    rows: dict[str, list[str]] = {}
    for report in reports:
        run_id = report.parent.name
        relative = report.relative_to(public)
        case_id = relative.parts[0]
        frequency = relative.parts[1] if len(relative.parts) == 4 else ""
        if not CASE_ID_PATTERN.fullmatch(case_id) or not RUN_ID_PATTERN.fullmatch(run_id):
            continue
        rows.setdefault(case_id, []).append(
            f'<tr><td><a href="{_href(*relative.parts[:-1])}">{html.escape(run_id)}</a></td>'
            f"<td>{html.escape(frequency)}</td>"
            f"<td>{html.escape(_run_timestamp(run_id))}</td>"
            f"<td>{html.escape(_report_config(report, case_id))}</td></tr>"
        )
    sections = "".join(
        f"<h2>Case {html.escape(case_id)}</h2>"
        "<table><thead><tr><th>Run</th><th>Frequency</th><th>Captured</th><th>Configuration</th></tr></thead>"
        f"<tbody>{''.join(case_rows)}</tbody></table>"
        for case_id, case_rows in sorted(rows.items())
    )
    if not sections:
        sections = '<p class="note">No reports published yet.</p>'
    generated = dt.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")
    index = public / "index.html"
    index.write_text(
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<title>cuBB GPU capacity reports</title>"
        f"<style>{INDEX_CSS}</style></head><body><main>"
        "<h1>cuBB GPU capacity reports</h1>"
        '<p class="note">Aerial GPU Benchmark CICD runs published from '
        "testBenches/perf/cicd_cases. Newest run first within each case.</p>"
        f'<p class="note">Index generated {html.escape(generated)}.</p>'
        f"{sections}</main></body></html>\n",
        encoding="utf-8",
    )
    return index


def publish(run_dir: Path, pages_root: Path, push: bool) -> Path:
    """Stage report.html as public/<case>/<frequency>MHz/<run_id>/index.html and refresh public/index.html.

    Args:
        run_dir: Completed CICD run directory containing report.html.
        pages_root: Checkout of cubb-capacity-pages.
        push: Commit and push origin HEAD when True.

    Returns:
        Destination index.html path.

    Raises:
        FileNotFoundError: Required files or git checkout are missing.
        ValueError: results.log case id or run directory name is not the expected layout.
    """
    report = run_dir / "report.html"
    if not report.is_file():
        raise FileNotFoundError(f"missing report: {report}")
    if not (pages_root / ".git").exists() or not (pages_root / "public").is_dir():
        raise FileNotFoundError(f"not a cubb-capacity-pages checkout: {pages_root}")
    case_id, run_id = _publish_ids(run_dir)
    destination_root = pages_root / "public" / case_id
    if FREQUENCY_PATTERN.fullmatch(run_dir.parent.name):
        destination_root /= run_dir.parent.name
    destination = destination_root / run_id / "index.html"
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(report, destination)
    root_index = write_root_index(pages_root)
    if push:
        _commit_and_push(
            pages_root,
            (destination, root_index),
            f"Publish {case_id} {run_id} HTML report",
        )
    return destination


def main() -> int:
    """Run the publisher."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run_dir",
        type=Path,
        nargs="?",
        help="Completed CICD run directory; omit to only rebuild public/index.html",
    )
    parser.add_argument(
        "--pages-root",
        type=Path,
        default=os.environ.get("CUBB_CAPACITY_PAGES_ROOT", ""),
        help="cubb-capacity-pages checkout (or CUBB_CAPACITY_PAGES_ROOT)",
    )
    parser.add_argument(
        "--push",
        action="store_true",
        default=os.environ.get("CUBB_CAPACITY_PAGES_PUSH") == "1",
        help="git commit and push after copying",
    )
    args = parser.parse_args()
    if not args.pages_root:
        print("error: set --pages-root or CUBB_CAPACITY_PAGES_ROOT", file=sys.stderr)
        return 2
    pages_root = args.pages_root.expanduser().resolve()
    if args.run_dir is None:
        index = write_root_index(pages_root)
        if args.push:
            _commit_and_push(pages_root, (index,), "Refresh published report index")
        print(f"Pages index: {index}")
        return 0
    destination = publish(args.run_dir.resolve(), pages_root, args.push)
    print(f"Pages copy: {destination}")
    print(f"Pages index: {pages_root / 'public' / 'index.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
