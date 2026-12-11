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

"""Generate human-readable gpu3gppchan reports from saved CI artifacts; never run tests."""

import argparse
import base64
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
import csv
import datetime as dt
import hashlib
import html
import json
import math
import statistics
from pathlib import Path
import re
import textwrap
import time
from typing import Any
import xml.etree.ElementTree as ET
import zipfile

COMPONENT = Path(__file__).resolve().parents[1]
LANES = ("calibration", "sweep", "python", "tdl/cdl", "native")
NUMBER = r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
KS_LINE = re.compile(r"- INFO - (.+?) KS statistic: ([0-9.]+), p-value: ([0-9.eE+-]+)")
NOTES = [
    "Wall time includes startup, initialization, I/O and verification. Nested case and seed times must not be added to lane totals.",
    "SLS Average CUDA event time and Average CPU clock time are reported averages per TTI, not individual TTI samples. CPU-clock measurements can include debug/H5 I/O. No percentiles are inferred from averages.",
    "SLS GPU memory usage is cudaMemGetInfo total-minus-free, in MiB despite its MB label. It includes other processes on a shared GPU and is not this model's allocation total or a peak measurement. CPU-only SLS prints zero without querying the GPU.",
    "TDL/CDL class and transmit-signal memory lines describe explicit allocation subsets. CRN payload, retained workspace, generation workspace and metadata are separate; CPU CRN values are host storage. Never add measurements from different seeds or invocations to estimate peak memory.",
    "N/A means a measurement was not recorded or does not apply; it does not mean zero. Reporting does not execute source files or scripts stored in the results directory.",
]
REPORT_FILES = {"summary.json", "manifest.json", "report.html", "report.md", "gpu3gppchan_report.pdf",
                "case_runtimes.csv", "stage_runtimes.csv", "calibration_metrics.csv", "seed_runtimes.csv", "latency.csv",
                "gpu_memory.csv", "crn_memory.csv", "scaling_summary.csv",
                "runtime-scaling.png", "memory-scaling.png"}


def read_json(path: Path, default: Any = None) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        import yaml
    except ImportError as error:
        raise ValueError("YAML parsing requires PyYAML from tooling/requirements.txt") from error
    return json_values(yaml.safe_load(path.read_text(encoding="utf-8")) or {})


def json_values(value: Any) -> Any:
    """Keep configuration sentinels descriptive without emitting invalid JSON NaN."""
    if isinstance(value, dict):
        return {str(key): json_values(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_values(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def finite(value: float | int | str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"Non-finite measurement: {value}")
    return number


def verdict(text: str) -> str:
    text = text.strip().upper()
    for status in ("FAIL", "TIMEOUT", "ERROR", "SKIP", "PASS", "INTERRUPTED", "RUNNING"):
        if text.startswith(status):
            return "FAIL" if status in ("TIMEOUT", "ERROR") else status
    return "UNKNOWN"


def duration(seconds: float | None) -> str:
    if seconds is None:
        return "N/A"
    seconds = round(seconds, 2)
    if seconds < 60:
        return f"{seconds:.2f} s"
    minutes, remainder = divmod(round(seconds, 1), 60)
    if minutes < 60:
        return f"{int(minutes)}m {remainder:04.1f}s"
    hours, minutes = divmod(minutes, 60)
    return f"{int(hours)}h {int(minutes):02}m {remainder:04.1f}s"


def case_record(cases: dict[tuple[str, str], dict[str, Any]], lane: str,
                name: str) -> dict[str, Any]:
    return cases.setdefault((lane, name), {"lane": lane, "case": name, "status": "UNKNOWN",
                                           "seconds": None, "time_source": None, "detail": "", "source": None})


def log_lines(path: Path) -> Iterator[tuple[int, str]]:
    if path.is_file():
        with path.open(encoding="utf-8", errors="replace") as stream:
            yield from enumerate(stream, 1)


def read_console(root: Path, log_path: Path,
                 warnings: list[str]) -> list[tuple[float | None, str]]:
    events = []
    timestamps = root / "console-timestamps.jsonl"
    if timestamps.is_file():
        for index, line in log_lines(timestamps):
            try:
                event = json.loads(line)
                events.append((finite(event["elapsed_seconds"]), str(event["line"])))
            except (ValueError, KeyError, TypeError):
                warnings.append(f"Ignored malformed timestamp record at {timestamps.name}:{index}")
    if not events and log_path.is_file():
        events = [(None, line.rstrip("\r\n")) for _index, line in log_lines(log_path)]
    return events


def parse_console(events: Iterable[tuple[float | None, str]],
                  cases: dict[tuple[str, str], dict[str, Any]]) -> tuple[
                      dict[str, dict[str, Any]], dict[str, dict[str, Any]],
                      list[dict[str, Any]], dict[str, float | None]]:
    lanes = {name: {"status": "UNKNOWN", "seconds": None, "time_source": None} for name in LANES}
    calibration, seeds, boundaries = {}, [], {}
    active_leg = active_seed = active_sweep = active_tdl = None
    for timestamp, line in events:
        match = re.match(r"\s+(calibration|sweep|python|tdl/cdl|native)\s+:\s+(.+)", line)
        if match:
            lanes[match[1]]["status"] = verdict(match[2])
        match = re.match(r">>> Leg: (\w+) \(seeds (\d+)-(\d+)\)", line)
        if match:
            active_leg = (match[1], timestamp)
            calibration[match[1]] = {"seed_start": int(match[2]), "seed_end": int(match[3])}
            case_record(cases, "calibration", match[1])
        match = re.match(r"--- Seed (\d+) / \d+ ---", line)
        if match and active_leg:
            active_seed = (int(match[1]), timestamp)
        if line.startswith("Generated: ") and active_leg and active_seed:
            seed, started = active_seed
            seeds.append({"case": active_leg[0], "seed": seed,
                          "seconds": timestamp-started if timestamp is not None and started is not None else None,
                          "file": line.removeprefix("Generated: "), "time_source": "console markers" if timestamp is not None else None})
            active_seed = None
        match = re.match(r"<<< Leg: (\w+) (.+) in (\d+)m (\d+)s", line)
        if match:
            row = case_record(cases, "calibration", match[1])
            row.update(status=verdict(match[2]), seconds=60*int(match[3])+int(match[4]),
                       time_source="runner elapsed seconds")
            if active_leg and timestamp is not None and active_leg[1] is not None:
                row.update(seconds=timestamp-active_leg[1], time_source="console markers")
            active_leg = active_seed = None
        match = re.match(r">>> \[([^\]]+)\]", line)
        if match:
            active_sweep = (match[1], timestamp)
        if active_sweep and re.match(r"^    (PASS|FAIL\(|TIMEOUT\(|SKIP\()", line):
            row = case_record(cases, "sweep", active_sweep[0])
            row.update(status=verdict(line), detail=line.strip())
            if timestamp is not None and active_sweep[1] is not None:
                row.update(seconds=timestamp-active_sweep[1], time_source="console markers")
            active_sweep = None
        if re.match(r"^\[(TDL|CDL|CDL angles/pathloss|Repeatability)\]", line) or line == "Summary":
            if active_tdl:
                name, started = active_tdl
                row = case_record(cases, "tdl/cdl", name)
                if timestamp is not None and started is not None:
                    row.update(seconds=timestamp-started, time_source="console markers")
            active_tdl = (line, timestamp) if line != "Summary" else None
        if line.startswith("Results root: ") and line.rstrip().endswith("/calibration"):
            boundaries.setdefault("calibration", timestamp)
        if line == "gpu3gppchan parameter sweep":
            boundaries.setdefault("sweep", timestamp)
        if line.startswith("SWEEP LEG: "):
            boundaries.setdefault("sweep_end", timestamp)
        if line == ">>> Building TDL/CDL examples" or line == "gpu3gppchan TDL/CDL H5 verification":
            boundaries.setdefault("tdl/cdl", timestamp)
        if line.startswith("Internal ctest changing into directory: "):
            boundaries.setdefault("native", timestamp)
    pairs = [("calibration", "calibration", "sweep"), ("sweep", "sweep", "sweep_end"),
             ("python", "sweep_end", "tdl/cdl"), ("tdl/cdl", "tdl/cdl", "native")]
    for name, first, last in pairs:
        start, end = boundaries.get(first), boundaries.get(last)
        if start is not None and end is not None and end >= start:
            lanes[name].update(seconds=end-start, time_source="console boundaries")
    return lanes, calibration, seeds, boundaries


def parse_junit(path: Path, lane: str, cases: dict[tuple[str, str], dict[str, Any]],
                warnings: list[str]) -> list[tuple[str, str, str, str]]:
    outputs = []
    if not path.is_file():
        return outputs
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as error:
        warnings.append(f"Cannot read {path}: {error}")
        return outputs
    for element in root.iter("testcase"):
        name = element.get("name", "unnamed")
        module = element.get("classname", "")
        label = f"{module}::{name}" if lane == "python" and module else name
        row = case_record(cases, lane, label)
        skipped = element.find("skipped") is not None or element.get("status") in ("notrun", "disabled")
        failure = element.find("failure") is not None or element.find("error") is not None
        row.update(status="SKIP" if skipped else "FAIL" if failure else "PASS",
                   seconds=finite(element.get("time")) if element.get("time") is not None else None,
                   time_source="JUnit" if element.get("time") is not None else None, source=str(path))
        for tag in ("system-out", "system-err"):
            text = element.findtext(tag)
            if text:
                outputs.append((lane, label, text, str(path) + "::" + label + "/" + tag))
    return outputs


def read_stages(results: Path, metadata: dict[str, Any],
                warnings: list[str]) -> list[dict[str, Any]]:
    """Prefer directly measured CI stages to inferred console boundaries."""
    path = results / "stage-timings.jsonl"
    stages = {}
    for number, line in log_lines(path):
        try:
            record = json.loads(line)
            name, status = record["name"], record["status"]
            if not isinstance(name, str) or not name or status not in ("RUNNING", "PASS", "FAIL"):
                raise ValueError("invalid stage name/status")
            seconds = finite(record["elapsed_seconds"]) if "elapsed_seconds" in record else None
            if seconds is not None and seconds < 0:
                raise ValueError("negative stage duration")
            if status == "RUNNING" and metadata.get("status") != "RUNNING":
                status = "INTERRUPTED" if metadata.get("status") == "INTERRUPTED" else "INCOMPLETE"
            stages[name] = {"name": name, "status": status, "seconds": seconds,
                            "exit_code": record.get("exit_code"), "started_utc": record.get("started_utc"),
                            "finished_utc": record.get("finished_utc"), "time_source": "direct stage timer",
                            "source": str(path), "source_line": number}
        except (ValueError, KeyError, TypeError):
            warnings.append(f"Ignored malformed stage timing at {path.name}:{number}")
    return list(stages.values())


def read_shell_timings(path: Path, cases: dict[tuple[str, str], dict[str, Any]],
                       warnings: list[str], calibration_case: str | None = None) -> tuple[
                           list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Read the few boundary records written by Bash time into ordinary logs."""
    stages, seeds, metadata = {}, [], {}
    for number, text in log_lines(path):
        fields = text.rstrip("\r\n").split("\t")
        marker = fields[0]
        if marker not in {"SUITE_START", "SUITE_RESULT", "STAGE_START", "STAGE_SECONDS",
                          "STAGE_RESULT", "CASE_SECONDS", "CASE_RESULT", "SEED_SECONDS"}:
            continue
        try:
            if marker == "SUITE_START":
                metadata["status"] = "INCOMPLETE"
            elif marker == "SUITE_RESULT":
                code, seconds = int(fields[1]), finite(fields[2])
                if seconds < 0:
                    raise ValueError("negative suite time")
                metadata.update(exit_code=code, elapsed_seconds=seconds,
                                status="PASS" if code == 0 else "INTERRUPTED" if code in (130, 143) else "FAIL")
            elif marker.startswith("STAGE_"):
                name = fields[1]
                row = stages.setdefault(name, {"name": name, "status": "INCOMPLETE", "seconds": None,
                                               "exit_code": None, "started_utc": None, "finished_utc": None,
                                               "time_source": "Bash time", "source": str(path), "source_line": number})
                if marker == "STAGE_SECONDS":
                    seconds = finite(fields[2])
                    if seconds < 0:
                        raise ValueError("negative stage time")
                    row["seconds"] = seconds
                elif marker == "STAGE_RESULT":
                    row.update(exit_code=int(fields[2]), status="PASS" if int(fields[2]) == 0 else "FAIL")
            elif marker.startswith("CASE_"):
                lane, name = fields[1:3]
                if lane not in LANES:
                    raise ValueError("unknown lane")
                row = case_record(cases, lane, name)
                if marker == "CASE_SECONDS":
                    seconds = finite(fields[3])
                    if seconds < 0:
                        raise ValueError("negative case time")
                    row.update(seconds=seconds, time_source="Bash time", source=str(path))
                else:
                    result = fields[3]
                    status = ("PASS" if int(result) == 0 else "FAIL") if result.isdigit() else verdict(result)
                    if status == "UNKNOWN":
                        raise ValueError("unknown case result")
                    row.update(status=status)
            elif calibration_case is not None:
                seconds = finite(fields[2])
                if seconds < 0:
                    raise ValueError("negative seed time")
                seeds.append({"case": calibration_case, "seed": int(fields[1]), "seconds": seconds,
                              "file": None, "time_source": "Bash time (simulation only)"})
        except (ValueError, IndexError):
            warnings.append(f"Ignored malformed timing record at {path}:{number}")
    return list(stages.values()), seeds, metadata


def latency_row(lane: str, case: str, seed: int | None, run: int, source: str, line: int,
                kind: str, value: float | str, statistic: str = "mean", count: int | None = None,
                tti: int | None = None) -> dict[str, Any]:
    return {"lane": lane, "case": case, "seed": seed, "invocation": run, "kind": kind,
            "statistic": statistic, "value_ms": finite(value), "tti_count": count, "tti_index": tti,
            "source": source, "source_line": line}


def parse_telemetry(lines: Iterable[tuple[int, str]], lane: str, name: str,
                    source: str) -> tuple[
                        list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse only logged quantities; completion timestamps are not TTI timings."""
    latency, memory, crn = [], [], []
    seed = None
    invocation = 0
    n_tti = None
    current_case = name
    gpu_seen = set()
    cpu_seen = set()
    for number, raw in lines:
        text = raw.strip()
        if lane == "python":
            # With -s, native output can start on the progress line. Strip the
            # prefix to retain the measurement, without treating it as ownership.
            prefix = re.match(r"^\S+\.py::.*?\s+(?=Configuration:|Number of TTIs:|"
                              r"Average (?:CUDA event|CPU clock) time:|Timing in ms using |"
                              r"TTI timing:|GPU memory usage:|CRN: spatial consistency level)", text)
            if prefix:
                text = text[prefix.end():]
        match = re.match(r"--- Seed (\d+) /", text)
        if match:
            seed, invocation, n_tti = int(match[1]), 0, None
        if text == "Configuration:":
            invocation += 1
            n_tti = None
        if lane == "tdl/cdl" and re.match(r"^\[(TDL|CDL|CDL angles/pathloss|Repeatability)\]", text):
            current_case, invocation = text, 0
        match = re.match(r"(?:TDL|CDL) channel test: tx time signals use " + NUMBER + r" MB GPU memory", text)
        if match:
            invocation += 1
            memory.append({"lane": lane, "case": current_case, "seed": seed, "invocation": invocation,
                           "kind": "tx_signal_explicit_payload", "value_mib": finite(match[1]),
                           "scope": "logged allocation subset", "source": source, "source_line": number})
        match = re.match(r"Number of TTIs:\s*(\d+)", text)
        if match:
            n_tti = int(match[1])
        match = re.match(r"Average (CUDA event|CPU clock) time:\s*" + NUMBER + r" ms", text)
        if match:
            kind = "gpu_cuda_event" if match[1] == "CUDA event" else "cpu_clock"
            latency.append(latency_row(lane, current_case, seed, invocation, source, number,
                                       kind, match[2], count=n_tti))
            (gpu_seen if kind == "gpu_cuda_event" else cpu_seen).add((current_case, seed, invocation))
        match = re.match(r"Timing in ms using (cudaEvent|CPU clock) \(avg over (\d+) iterations\):\s*"
                         r"avg " + NUMBER + r" \(min " + NUMBER + r", max " + NUMBER + r"\)", text)
        if match:
            kind = "gpu_cuda_event" if match[1] == "cudaEvent" else "cpu_clock"
            for stat, value in zip(("mean", "min", "max"), match.group(3, 4, 5)):
                latency.append(latency_row(lane, current_case, seed, invocation, source, number,
                                           kind, value, stat, int(match[2])))
        match = re.match(r"TTI timing: index=(\d+), cpu_ms=" + NUMBER + r"(?:, gpu_ms=" + NUMBER + r")?", text)
        if match:
            latency.append(latency_row(lane, current_case, seed, invocation, source, number,
                                       "cpu_clock", match[2], "sample", tti=int(match[1])))
            if match[3] is not None:
                latency.append(latency_row(lane, current_case, seed, invocation, source, number,
                                           "gpu_cuda_event", match[3], "sample", tti=int(match[1])))
        match = re.match(r"GPU memory usage:\s*" + NUMBER + r" MB", text)
        if match:
            memory.append({"lane": lane, "case": current_case, "seed": seed, "invocation": invocation,
                           "kind": "device_used_snapshot", "value_mib": finite(match[1]), "scope": "whole device",
                           "source": source, "source_line": number})
        match = re.match(r"(?:TDL|CDL) channel class uses " + NUMBER + r" MB GPU memory", text)
        if match:
            memory.append({"lane": lane, "case": current_case, "seed": seed, "invocation": invocation,
                           "kind": "channel_explicit_payload", "value_mib": finite(match[1]),
                           "scope": "logged allocation subset", "source": source, "source_line": number})
        if text.startswith("CRN: spatial consistency level"):
            values = {"lane": lane, "case": current_case, "seed": seed, "invocation": invocation,
                      "source": source, "source_line": number}
            for key, pattern in [("consistency_level", r"spatial consistency level (\d+)"),
                                 ("fields", r", (\d+) fields"), ("floor_layers", r", (\d+) indoor floor layers"),
                                 ("field_bytes", r"field payload (\d+) bytes"),
                                 ("workspace_retained_bytes", r"FFT workspace (\d+) bytes retained"),
                                 ("generation_workspace_bytes", r"FFT generation workspace (\d+) bytes"),
                                 ("metadata_bytes", r"metadata (\d+) bytes"),
                                 ("pinned_host_bytes", r"pinned host staging (\d+) bytes")]:
                found = re.search(pattern, text)
                values[key] = int(found[1]) if found else None
            crn.append(values)
    for entry in memory:
        key = (entry["case"], entry["seed"], entry["invocation"])
        if entry["kind"] == "device_used_snapshot" and entry["value_mib"] == 0:
            entry["scope"] = "CPU-only reported zero; device not queried" if key in cpu_seen and key not in gpu_seen else "device or CPU sentinel; mode unavailable"
    for entry in crn:
        key = (entry["case"], entry["seed"], entry["invocation"])
        entry["backend"] = "GPU" if key in gpu_seen else "CPU" if key in cpu_seen else "not recorded"
    return latency, memory, crn


def telemetry_identity(record: dict[str, Any]) -> tuple[tuple[str, Any], ...]:
    """Identify measurements including ownership and context, excluding provenance."""
    return tuple(sorted((key, value) for key, value in record.items()
                        if key not in {"source", "source_line"}))


def uncaptured_python_lines(lines: list[tuple[int, str]],
                            junit_outputs: Sequence[tuple[str, str, str, str]]) -> list[tuple[int, str]]:
    """Exclude terminal capture copies only with matching test/stream provenance."""
    outputs = {(name, source.rsplit("/", 1)[-1]): text.replace("\r\n", "\n")
               for lane, name, text, source in junit_outputs if lane == "python"}
    remaining = []
    owner = None
    index = 0
    while index < len(lines):
        _number, text = lines[index]
        header = re.match(r"^_{3,}\s+(.+?)\s+_{3,}$", text)
        if header:
            node = re.sub(r"^ERROR at (?:setup|teardown) of ", "", header[1])
            node = node.replace(".py::", ".").replace("::", ".").replace("/", ".")
            matches = {name for name, _stream in outputs
                       if name.replace("::", ".") == node
                       or name.replace("::", ".").endswith("." + node)}
            owner = next(iter(matches)) if len(matches) == 1 else None
        capture = re.match(r"^-{3,} Captured (stdout|stderr) (?:setup|call|teardown) -{3,}$", text)
        if capture:
            end = index + 1
            while end < len(lines):
                boundary = lines[end][1]
                if (re.match(r"^([-_=])\1{2,}.*\1{3,}$", boundary)
                        or re.match(r"^-+ generated xml file: .+ -+$", boundary)
                        or boundary.startswith(("STAGE_", "SUITE_"))):
                    break
                end += 1
            block = "\n".join(line for _number, line in lines[index + 1:end]).strip("\n")
            captured = outputs.get((owner, "system-out" if capture[1] == "stdout" else "system-err"), "")
            # Match complete lines within that test's JUnit stream, rather than
            # comparing numeric payloads from potentially independent runs.
            if block and "\n" + block + "\n" in "\n" + captured.strip("\n") + "\n":
                index = end
                continue
        if re.match(r"^={3,}.*={3,}$", text) or text.startswith(("STAGE_", "SUITE_")):
            owner = None
        remaining.append(lines[index])
        index += 1
    return remaining


def collect_scaling(results: Path, warnings: list[str]) -> dict[str, Any]:
    """Summarize saved benchmark records without executing the benchmark."""
    candidates = (results / "python/scaling/measurements.json",
                  results / "scaling/measurements.json", results / "measurements.json")
    path = next((path for path in candidates if path.is_file()), None)
    if path is None:
        return {"status": "NOT_RUN", "summary": [], "source": None}
    try:
        matrix = read_yaml(COMPONENT / "config/scaling_matrix.yaml")
        ue_counts, repeat_ids = matrix["ue_counts"], matrix["repeat_ids"]
        data = read_json(path)
        measurements = data["measurements"]
        antennas = data["metadata"]["bs_antennas"]
        if (not isinstance(measurements, list) or not isinstance(antennas, list) or not antennas
                or any(type(ant) is not int or ant <= 0 or ant % 2 for ant in antennas)
                or len(set(antennas)) != len(antennas)):
            raise ValueError("Invalid scaling matrix")
        keys = [(row["bs_antennas"], row["ues"], row["repeat"]) for row in measurements]
        expected = {(ant, ue, repeat) for ant in antennas for ue in ue_counts for repeat in repeat_ids}
        complete = len(keys) == len(set(keys)) and set(keys) == expected
        summary = []
        for ant in antennas:
            for ue in ue_counts:
                rows = [row for row in measurements if row["bs_antennas"] == ant and row["ues"] == ue]
                def valid(row: dict[str, Any]) -> bool:
                    try:
                        return (row.get("status") == "PASS" and row.get("exit_code") == 0
                                and row.get("completed_ttis") == 10
                                and all(finite(row.get(field)) >= 0
                                        for field in ("cuda_ms", "host_ms", "sampled_peak_mib")))
                    except (ValueError, TypeError, OverflowError):
                        return False
                good = [row for row in rows if valid(row)]
                item = {"bs_antennas": ant, "ues": ue, "successful_repeats": len(good),
                        "status": "PASS" if len(rows) == len(good) == len(repeat_ids) and {row["repeat"] for row in rows} == set(repeat_ids) else "FAIL"}
                for field in ("cuda_ms", "host_ms"):
                    values = [float(row[field]) for row in good]
                    item[field] = statistics.median(values) if values else None
                    item[field + "_min"] = min(values) if values else None
                    item[field + "_max"] = max(values) if values else None
                item["maximum_whole_device_gpu_memory_mib"] = max((float(row["sampled_peak_mib"]) for row in good), default=None)
                summary.append(item)
        passed = complete and all(row["status"] == "PASS" for row in summary)
        if not passed:
            warnings.append("GPU scaling has incomplete, duplicate or failed process measurements. See raw benchmark artifacts.")
        return {"status": "PASS" if passed else "FAIL", "summary": summary, "source": str(path)}
    except (ValueError, TypeError, KeyError, OverflowError) as error:
        warnings.append(f"Cannot read GPU scaling measurements: {type(error).__name__}.")
        return {"status": "FAIL", "summary": [], "source": str(path)}


def write_scaling_plots(report: dict[str, Any], output: Path) -> list[dict[str, str]]:
    """Plot runtime and sampled maximum GPU memory from successful configurations."""
    rows = [row for row in report["scaling"]["summary"] if row["status"] == "PASS"]
    if not rows:
        for name in ("runtime-scaling.png", "memory-scaling.png"):
            (output / name).unlink(missing_ok=True)
        return []
    from matplotlib.figure import Figure
    plots = []
    specifications = [("cuda_ms", "GPU execution time (ms/TTI)", "runtime-scaling.png", "Runtime vs UE count"),
                      ("maximum_whole_device_gpu_memory_mib", "Maximum GPU memory (whole device, MiB)", "memory-scaling.png", "Maximum GPU memory (whole device) vs UE count")]
    styles = [("#238b45", "o", "-"), ("#2171b5", "x", "--"), ("#d95f02", "^", "-."), ("#756bb1", "s", ":")]
    for field, ylabel, filename, title in specifications:
        target = output / filename
        if not rows:
            target.unlink(missing_ok=True)
            continue
        fig = Figure(figsize=(9, 5.5), layout="constrained")
        ax = fig.subplots()
        for index, ant in enumerate(sorted({row["bs_antennas"] for row in rows})):
            series = sorted((row for row in rows if row["bs_antennas"] == ant), key=lambda row: row["ues"])
            color, marker, line = styles[index % len(styles)]
            x = [row["ues"] for row in series]
            y = [row[field] for row in series]
            errors = [[row[field] - row[field + "_min"] for row in series],
                      [row[field + "_max"] - row[field] for row in series]] if field == "cuda_ms" else None
            ax.errorbar(x, y, yerr=errors, label=f"{ant} BS elements", color=color,
                        marker=marker, linestyle=line, markersize=7, capsize=3,
                        markerfacecolor="none" if marker == "o" else color, zorder=5-index)
        ax.set(xscale="log", xlabel="UE count", ylabel=ylabel,
               title=title + (" (partial results)" if report["scaling"]["status"] != "PASS" else ""))
        ue_counts = read_yaml(COMPONENT / "config/scaling_matrix.yaml")["ue_counts"]
        ax.set_xticks(ue_counts, labels=[f"{ue:,}" for ue in ue_counts])
        ax.grid(True, alpha=.25)
        ax.legend()
        fig.savefig(target, dpi=160)
        fig.clear()
        plots.append({"case": "GPU scaling", "metric": title,
                      "status": report["scaling"]["status"], "path": str(target)})
    return plots


def collect(results: Path, log_path: Path, thresholds_path: Path | None) -> dict[str, Any]:
    warnings, cases = [], {}
    metadata = read_json(results / "run-metadata.json", {})
    patch = results / "local-changes.patch"
    if "tracked_changes_at_start" not in metadata and patch.is_file():
        metadata["tracked_changes_at_start"] = bool(patch.stat().st_size)
    events = read_console(results, log_path, warnings)
    lanes, calibration, seeds, boundaries = parse_console(events, cases)
    shell_stages, _shell_seeds, shell_metadata = read_shell_timings(log_path, cases, warnings)
    metadata.update(shell_metadata)
    junit_outputs = parse_junit(results / "python/pytest.xml", "python", cases, warnings)
    junit_outputs += parse_junit(results / "native/ctest.xml", "native", cases, warnings)
    scaling = collect_scaling(results, warnings)
    if thresholds_path is None:
        recorded = results / "ks_thresholds-at-run.yaml"
        thresholds_path = recorded if recorded.is_file() else COMPONENT / "test/ks_thresholds.yaml"
        if not recorded.is_file():
            warnings.append("Thresholds were not snapshotted; comparisons use the current repository limits, not proven run-time limits.")
    thresholds = read_yaml(thresholds_path).get("legs", {})
    metrics, plots, telemetry_sources = [], [], []
    active_legs = {path.parent.name for pattern in ("*/analysis.log", "*/run.log", "*/cdf_*.png")
                   for path in (results / "calibration").glob(pattern)} | set(calibration)
    for leg in sorted(active_legs, key=lambda value: (not value.startswith("uma"), value)):
        leg_root = results / "calibration" / leg
        row = case_record(cases, "calibration", leg)
        row["source"] = str(leg_root / "run.log")
        observed = {}
        for _number, line in log_lines(leg_root / "analysis.log"):
            match = KS_LINE.search(line)
            if match:
                name, value, p_value = match[1].strip(), finite(match[2]), finite(match[3])
                if name not in observed or value > observed[name][0]:
                    observed[name] = (value, p_value)
        names = set(observed) | set(thresholds.get(leg, {}))
        for name in sorted(names):
            value, p_value = observed.get(name, (None, None))
            limit = thresholds.get(leg, {}).get(name, {}).get("threshold")
            if limit is not None:
                limit = finite(limit)
            metrics.append({"case": leg, "metric": name, "ks": value, "p_value": p_value,
                            "threshold": limit, "status": "MISSING" if value is None else "UNGATED" if limit is None
                            else "PASS" if value <= limit else "FAIL"})
        info = calibration.setdefault(leg, {})
        config_path = None
        for _number, line in log_lines(leg_root / "run.log"):
            if line.startswith("YAML config: "):
                config_path = results / "config-at-run" / Path(line.strip().removeprefix("YAML config: ")).name
                break
        info["config"] = read_yaml(config_path) if config_path else {}
        info["config_source"] = str(config_path) if config_path and config_path.is_file() else None
        for path in sorted(leg_root.glob("cdf_*.png")):
            if not path.resolve().is_relative_to(results):
                warnings.append(f"Skipped CDF outside results tree: {path.name}")
                continue
            label = {"cdf_coupling_loss_rsrp": "Coupling Loss", "cdf_sir_geometry_rsrp": "SIR",
                     "cdf_sinr_geometry_rsrp": "SINR"}.get(path.stem)
            if label is None:
                label = path.stem.removeprefix("cdf_").split("_")[0].upper()
                if label not in {metric["metric"] for metric in metrics if metric["case"] == leg}:
                    label = path.stem.removeprefix("cdf_").replace("_", " ")
            match = next((m for m in metrics if m["case"] == leg and m["metric"] == label), None)
            plots.append({"case": leg, "metric": label, "path": str(path),
                          "status": match["status"] if match else "SUPPLEMENTAL"})
        if (leg_root / "run.log").is_file():
            telemetry_sources.append(("calibration", leg, leg_root / "run.log"))
    for _index, line in log_lines(results / "sweep/summary.tsv"):
        fields = line.rstrip("\r\n").split("\t", 2)
        if len(fields) == 3:
            status, name, description = fields
            row = case_record(cases, "sweep", name)
            row.update(status=verdict(status), detail=status+"; "+description)
    for path in sorted((results / "sweep/runs").glob("*/run.log")):
        case_record(cases, "sweep", path.parent.name)["source"] = str(path)
        telemetry_sources.append(("sweep", path.parent.name, path))
    tdl_path = results / "tdl_cdl/run.log"
    if tdl_path.is_file():
        telemetry_sources.append(("tdl/cdl", "", tdl_path))
        tdl_text = tdl_path.read_text(encoding="utf-8", errors="replace")
        for found in re.finditer(r"^\[(?:TDL|CDL|CDL angles/pathloss|Repeatability)\].*$", tdl_text, re.M):
            case_record(cases, "tdl/cdl", found[0])
    tdl_summary = results / "tdl_cdl/summary.txt"
    tdl_status = "UNKNOWN"
    if tdl_summary.is_file():
        match = re.search(r"TDL/CDL verification:\s*(\w+)", tdl_summary.read_text(encoding="utf-8"))
        if match:
            tdl_status = verdict(match[1])
            if lanes["tdl/cdl"]["status"] == "UNKNOWN":
                lanes["tdl/cdl"]["status"] = tdl_status
        for row in cases.values():
            if row["lane"] == "tdl/cdl" and tdl_status == "PASS":
                row.update(status="PASS", source=str(tdl_summary))
    if tdl_status == "FAIL":
        warnings.append("TDL/CDL failed; per-case status remains unknown unless individually recorded. See the verification log.")
    latency, memory, crn = [], [], []
    for lane, name, path in telemetry_sources:
        records = parse_telemetry(log_lines(path), lane, name, str(path))
        for destination, values in zip((latency, memory, crn), records):
            destination.extend(values)
    for lane, name, text, source in junit_outputs:
        records = parse_telemetry(enumerate(text.splitlines(), 1), lane, name, source)
        for destination, values in zip((latency, memory, crn), records):
            destination.extend(values)
    # Legacy -s console output can be buffered across test boundaries. Preserve
    # measurements without guessing a test owner from pytest progress lines.
    python_lines, in_python = [], False
    for number, (_timestamp, line) in enumerate(events, 1):
        if line.startswith("STAGE_START\t"):
            in_python = line == "STAGE_START\tpython"
        if "collected " in line and " items" in line:
            in_python = True
        if line == ">>> Building TDL/CDL examples" or line.startswith("Internal ctest changing"):
            in_python = False
        if in_python:
            python_lines.append((number, line))
    if python_lines:
        python_lines = uncaptured_python_lines(python_lines, junit_outputs)
        records = parse_telemetry(python_lines, "python", "Unattributed (console output)", str(log_path))
        for destination, values in zip((latency, memory, crn), records):
            captured = Counter(telemetry_identity(row) for row in destination if row["lane"] == "python")
            for row in values:
                identity = telemetry_identity(row)
                # Equal payloads alone do not establish that a console row is
                # a copy of a captured test's measurement. Keep unmatched rows.
                if captured[identity]:
                    captured[identity] -= 1
                else:
                    destination.append(row)
        if any(row["lane"] == "python" and row["case"] == "Unattributed (console output)"
               for rows in (latency, memory, crn) for row in rows):
            warnings.append("Python console telemetry has no reliable test ownership; shown as unattributed. "
                            "Use per-test captured JUnit output for test-level measurements.")
    # Older plain logs retain seed identities even when durations were not measured.
    for path in (results / "calibration").glob("*/run.log"):
        if not any(seed["case"] == path.parent.name for seed in seeds):
            current_seed = None
            for _number, text in log_lines(path):
                match = re.match(r"--- Seed (\d+) /", text)
                if match:
                    current_seed = int(match[1])
                if text.startswith("Generated: ") and current_seed is not None:
                    seeds.append({"case": path.parent.name, "seed": current_seed, "seconds": None,
                                  "file": text.strip().removeprefix("Generated: "), "time_source": None})
                    current_seed = None
    seed_records = {(row["case"], row["seed"]): row for row in seeds}
    for lane, name, path in telemetry_sources:
        _stages, measured_seeds, _metadata = read_shell_timings(
            path, cases, warnings, name if lane == "calibration" else None)
        for measured in measured_seeds:
            key = (measured["case"], measured["seed"])
            row = seed_records.setdefault(key, measured)
            row.update({key:value for key, value in measured.items() if value is not None})
    seeds = list(seed_records.values())
    for lane in ("python", "native"):
        rows = [row for row in cases.values() if row["lane"] == lane]
        if lanes[lane]["status"] == "UNKNOWN" and rows:
            # This is the JUnit suite result, not a claim that its build step ran.
            lanes[lane].update(status="FAIL" if any(row["status"] == "FAIL" for row in rows)
                               else "PASS" if all(row["status"] == "PASS" for row in rows) else "SKIP",
                               status_source="JUnit cases only")
    elapsed = metadata.get("elapsed_seconds")
    if elapsed is not None:
        elapsed = finite(elapsed)
        native_start = boundaries.get("native")
        if native_start is not None and elapsed >= native_start:
            lanes["native"].update(seconds=elapsed-native_start, time_source="console boundaries plus run metadata")
    for path in (results / "native/ctest.log",):
        if lanes["native"]["seconds"] is None:
            for _number, text in log_lines(path):
                match = re.search(r"Total Test time \(real\) =\s*" + NUMBER + r" sec", text)
                if match:
                    lanes["native"].update(seconds=finite(match[1]), time_source="CTest elapsed seconds")
    stages = list({row["name"]:row for row in [*read_stages(results, metadata, warnings), *shell_stages]}.values())
    for stage in stages:
        if stage["name"] in lanes:
            lanes[stage["name"]].update({key:stage[key] for key in ("status", "seconds", "time_source")})
    # A concrete failure remains a failure even if the summary/timer is missing
    # or incorrectly reports success. Missing cases never establish a pass.
    for lane in {row["lane"] for row in cases.values() if row["status"] == "FAIL"}:
        lanes[lane].update(status="FAIL", status_source="recorded case failure")
    missing = [row for row in metrics if row["status"] == "MISSING"]
    if missing:
        warnings.append(f"{len(missing)} expected KS measurements are missing from analysis logs; lane status comes from the runner, not complete revalidation.")
    if active_legs and not plots:
        warnings.append("Calibration artifacts contain no CDF PNGs; plots cannot be reproduced without running analysis separately.")
    if not latency:
        warnings.append("No latency observations were found in the saved logs.")
    if not memory:
        warnings.append("No GPU-memory observations were found in the saved logs.")
    metadata_status = str(metadata.get("status", "")).upper()
    if metadata_status in ("RUNNING", "INTERRUPTED", "ERROR"):
        overall = metadata_status
    elif scaling["status"] == "FAIL" or metadata_status == "FAIL" or metadata.get("exit_code") not in (None, 0) or any(value["status"] == "FAIL" for value in [*lanes.values(), *stages]):
        overall = "FAIL"
    elif metadata_status == "INCOMPLETE" or any(stage["status"] == "INCOMPLETE" for stage in stages):
        overall = "INCOMPLETE"
    elif all(value["status"] in ("PASS", "SKIP") for value in lanes.values()):
        overall = "PASS"
    else:
        overall = "INCOMPLETE"
    if metadata.get("source_unchanged") is False:
        warnings.append("Source hashes changed during the run; inspect run-metadata.json and source-sha256.json before attributing results to a single source revision.")
    if elapsed is None:
        warnings.append("Total suite wall time was not recorded.")
    if not (results / "python/pytest.xml").is_file():
        warnings.append("Python JUnit is missing; individual Python test durations are unavailable.")
    if not (results / "native/ctest.xml").is_file():
        warnings.append("Native JUnit is missing; individual native test durations are unavailable.")
    if any(row["seconds"] is None for row in cases.values()):
        warnings.append("Some case durations were not recorded in logs or JUnit.")
    if not any(row["statistic"] == "sample" for row in latency):
        warnings.append("Individual TTI samples were not logged. Only reported averages/minima/maxima are available.")
    rows = sorted(cases.values(), key=lambda row: (LANES.index(row["lane"]), row["case"]))
    return {"schema_version": 1, "overall": overall, "elapsed_seconds": elapsed,
            "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "metadata": metadata,
            "lanes": lanes, "stages": stages, "cases": rows, "calibration": calibration, "metrics": metrics,
            "plots": plots, "scaling": scaling, "seeds": seeds, "latency": latency, "memory": memory, "crn": crn,
            "thresholds_source": str(thresholds_path), "notes": NOTES,
            "warnings": warnings, "results": str(results)}


def number_text(value: float | None, precision: int = 3) -> str:
    return "N/A" if value is None else f"{value:.{precision}f}"


def telemetry_summary(report: dict[str, Any]) -> list[list[str]]:
    groups = {}
    for collection in ("latency", "memory", "crn"):
        for record in report[collection]:
            key = record["lane"], record["case"]
            group = groups.setdefault(key, {"gpu": [], "cpu": [], "device": [], "fields": [], "scratch": []})
            if collection == "latency" and record["statistic"] == "mean":
                group["gpu" if record["kind"] == "gpu_cuda_event" else "cpu"].append(record["value_ms"])
            elif collection == "memory" and record["kind"] == "device_used_snapshot" and record["scope"] == "whole device":
                group["device"].append(record["value_mib"])
            elif collection == "crn":
                if record["field_bytes"] is not None:
                    group["fields"].append(record["field_bytes"] / (1024*1024))
                if record["generation_workspace_bytes"] is not None:
                    group["scratch"].append(record["generation_workspace_bytes"] / (1024*1024))
    return [[lane, name, number_text(sum(values["gpu"])/len(values["gpu"])) if values["gpu"] else "N/A",
             number_text(sum(values["cpu"])/len(values["cpu"])) if values["cpu"] else "N/A",
             number_text(max(values["device"]), 2) if values["device"] else "N/A",
             number_text(max(values["fields"]), 2) if values["fields"] else "N/A",
             number_text(max(values["scratch"]), 2) if values["scratch"] else "N/A"]
            for (lane, name), values in sorted(groups.items())]


def memory_summary(report: dict[str, Any]) -> list[list[str]]:
    groups = {}
    for record in report["memory"]:
        key = record["lane"], record["case"], record["kind"], record["scope"]
        groups[key] = max(groups.get(key, 0), record["value_mib"])
    return [[lane+" / "+name, kind.replace("_", " "), scope, number_text(value, 2)]
            for (lane, name, kind, scope), value in sorted(groups.items())]


def sections(report: dict[str, Any]) -> list[tuple[Any, ...]]:
    """Presentation data shared by the HTML, Markdown and PDF writers."""
    metadata = report["metadata"]
    dirty = {True: "yes (saved patch)", False: "no", None: "not recorded"}.get(metadata.get("tracked_changes_at_start"), "not recorded")
    blocks = [("heading", "gpu3GPPChan CI report"), ("text",
                                                     f"Recorded result: {report['overall']}. Total wall time: {duration(report['elapsed_seconds'])}."),
              ("heading", "Lanes"), ("table", ["Lane", "Result", "Wall time", "Timing evidence"],
                                     [[name, info["status"], duration(info["seconds"]), info["time_source"] or "N/A"]
                                      for name, info in report["lanes"].items()]), ("heading", "Measurement definitions")]
    if metadata.get("head"):
        blocks.insert(2, (
            "text",
            f"Branch: {metadata.get('branch') or 'not recorded'}; revision: {metadata['head']}. "
            f"Tracked local changes at start: {dirty}."
        ))
    blocks.extend(("text", text) for text in report["notes"])
    if report["stages"]:
        blocks.extend([
            ("heading", "Direct stage runtimes"),
            ("text", "Measured around each executed command. Build and test stages are part of total suite wall time; per-case/seed timings are nested within their stage."),
            ("table", ["Stage", "Result", "Wall time", "Exit code"],
             [[r["name"], r["status"], duration(r["seconds"]), r["exit_code"] if r["exit_code"] is not None else "N/A"]
              for r in report["stages"]]),
        ])
    if report["warnings"]:
        blocks.append(("heading", "Missing evidence and limitations"))
        blocks.extend(("text", text) for text in report["warnings"])
    blocks.extend([("heading", "Calibration comparisons"), ("text",
                                                            "All limits and observed metrics are read from artifacts. A comparison PASS means the selected KS limit is met, not exact reference agreement. "
                                                            "Threshold source: " + report["thresholds_source"]),
                   ("table", ["Case", "Metric", "KS", "Limit", "Result"],
                    [[r["case"], r["metric"], number_text(r["ks"], 4), number_text(r["threshold"], 4), r["status"]] for r in report["metrics"]]),
                   ("appendix_heading", "All case runtimes"), ("appendix_table", ["Lane", "Case", "Result", "Wall time", "Evidence"],
                                                               [[r["lane"], r["case"], r["status"], duration(r["seconds"]), r["time_source"] or "N/A"] for r in report["cases"]]),
                   ("heading", "Latency and memory by case"), ("text",
                                                               "GPU/CPU latency columns average the logged per-invocation means; they are not pooled samples or tail percentiles. "
                                                               "Device-used memory is the maximum logged whole-device snapshot. CRN payload and generation scratch are maxima of separate logged quantities, in MiB, and are not summed."),
                   ("table", ["Lane / case", "GPU mean ms/TTI", "CPU mean ms/TTI", "Device used MiB", "CRN payload MiB", "CRN scratch MiB"],
                    [[lane+" / "+name, *values] for lane, name, *values in telemetry_summary(report)]),
                   ("appendix_heading", "Logged GPU-memory observations"), ("appendix_table",
                                                                            ["Lane / case", "Measurement", "Scope", "Maximum logged MiB"], memory_summary(report)),
                   ("appendix_heading", "Calibration seed runtimes"), ("appendix_table", ["Case", "Seed", "Wall time", "Evidence"],
                                                                       [[r["case"], r["seed"], duration(r["seconds"]), r["time_source"] or "N/A"] for r in report["seeds"]])])
    scaling = report.get("scaling", {})
    if scaling.get("source"):
        blocks.extend([
            ("heading", "GPU scaling benchmark"),
            ("text", "Result: " + scaling["status"] + ". Runtime is the median of process means over ten TTIs after warm-up. Memory is the maximum eligible whole-device sample across the repeats, including baseline usage and any concurrent allocations. Missing samples are unavailable, never zero."),
            ("table", ["BS elements", "UEs", "Passed repeats", "Result", "GPU ms/TTI", "Host ms/TTI", "Max GPU MiB (whole device)"],
             [[row["bs_antennas"], row["ues"], row["successful_repeats"], row["status"],
               number_text(row["cuda_ms"]), number_text(row["host_ms"]), number_text(row["maximum_whole_device_gpu_memory_mib"])]
              for row in scaling["summary"]]),
        ])
    return blocks


def write_csv(path: Path, records: Iterable[dict[str, Any]], fields: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)


def write_data(report: dict[str, Any], output: Path) -> None:
    write_csv(output / "scaling_summary.csv", report.get("scaling", {}).get("summary", []),
              ["bs_antennas", "ues", "successful_repeats", "status", "cuda_ms", "cuda_ms_min", "cuda_ms_max",
               "host_ms", "host_ms_min", "host_ms_max", "maximum_whole_device_gpu_memory_mib"])
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for filename, records, fields in [
        ("stage_runtimes.csv", report["stages"], ["name", "status", "seconds", "exit_code", "started_utc", "finished_utc", "time_source", "source", "source_line"]),
        ("case_runtimes.csv", report["cases"], ["lane", "case", "status", "seconds", "time_source", "detail", "source"]),
        ("calibration_metrics.csv", report["metrics"], ["case", "metric", "ks", "p_value", "threshold", "status"]),
        ("seed_runtimes.csv", report["seeds"], ["case", "seed", "seconds", "time_source", "file"]),
        ("latency.csv", report["latency"], ["lane", "case", "seed", "invocation", "kind", "statistic", "value_ms",
                                            "tti_count", "tti_index", "source", "source_line"]),
        ("gpu_memory.csv", report["memory"], ["lane", "case", "seed", "invocation", "kind", "value_mib", "scope", "source", "source_line"]),
        ("crn_memory.csv", report["crn"], ["lane", "case", "seed", "invocation", "backend", "consistency_level",
                                           "fields", "floor_layers", "field_bytes", "workspace_retained_bytes", "generation_workspace_bytes",
                                           "metadata_bytes", "pinned_host_bytes", "source", "source_line"]),
    ]:
        write_csv(output / filename, records, fields)


def write_text_reports(report: dict[str, Any], output: Path,
                       blocks: Sequence[tuple[Any, ...]]) -> None:
    web = ["<!doctype html><html lang='en'><meta charset='utf-8'><title>gpu3GPPChan CI report</title><style>",
           "body{font:15px system-ui,sans-serif;max-width:1250px;margin:36px auto;padding:0 24px;color:#18354d}",
           "table{border-collapse:collapse;width:100%;margin-bottom:24px}th,td{padding:7px;border-bottom:1px solid #d6e1e8;text-align:left;overflow-wrap:anywhere}",
           "th{background:#eff4f7}img{width:100%;height:auto}section{break-before:page}h2{margin-top:30px}</style><body>"]
    markdown = []

    def add(block: tuple[Any, ...]) -> None:
        kind = block[0].removeprefix("appendix_")
        if kind == "heading":
            web.append("<h2>" + html.escape(block[1]) + "</h2>")
            markdown.append("## " + html.escape(block[1]) + "\n")
        elif kind == "text":
            web.append("<p>" + html.escape(block[1]) + "</p>")
            markdown.append(html.escape(block[1]) + "\n")
        elif kind == "table":
            headers, rows = block[1:]
            web.append("<table><thead><tr>" + "".join("<th>"+html.escape(str(h))+"</th>" for h in headers) + "</tr></thead><tbody>")
            for row in rows:
                web.append("<tr>" + "".join("<td>"+html.escape(str(value))+"</td>" for value in row) + "</tr>")
            web.append("</tbody></table>")
            clean = lambda value: html.escape(str(value)).replace("|", "\\|").replace("\n", " ")
            markdown.extend(["| " + " | ".join(headers)+" |", "| "+" | ".join("---" for _ in headers)+" |"])
            markdown.extend("| "+" | ".join(clean(value) for value in row)+" |" for row in rows)
            markdown.append("")

    for block in blocks:
        if not block[0].startswith("appendix_"):
            add(block)
    web.append("<h2>Calibration CDFs</h2>")
    markdown.append("## Calibration CDFs\n")
    for plot in report["plots"]:
        title = f"{plot['case']} / {plot['metric']} ({plot['status']})"
        data = base64.b64encode(Path(plot["path"]).read_bytes()).decode("ascii")
        web.extend(["<section><h3>"+html.escape(title)+"</h3>",
                    f'<img alt="{html.escape(title, quote=True)}" src="data:image/png;base64,{data}"></section>'])
        markdown.append(html.escape(title+" — "+Path(plot["path"]).name)+"\n")
    if report.get("scaling_plots"):
        web.append("<h2>GPU scaling figures</h2>")
        markdown.append("## GPU scaling figures\n")
        for plot in report["scaling_plots"]:
            title = plot["metric"]
            data = base64.b64encode(Path(plot["path"]).read_bytes()).decode("ascii")
            web.extend(["<h3>" + html.escape(title) + "</h3>",
                        f'<img alt="{html.escape(title, quote=True)}" src="data:image/png;base64,{data}">'])
            markdown.append(f'![{title}]({Path(plot["path"]).name})\n')
    for block in blocks:
        if block[0].startswith("appendix_"):
            add(block)
    web.append("</body></html>")
    (output / "report.html").write_text("\n".join(web), encoding="utf-8")
    (output / "report.md").write_text("\n".join(markdown), encoding="utf-8")


class PdfReport:
    """Paginate text/tables with the already-required Matplotlib PDF backend."""

    def __init__(self, path: Path) -> None:
        try:
            import matplotlib
            matplotlib.use("Agg")
            from matplotlib.backends.backend_pdf import PdfPages
            from matplotlib.figure import Figure
            from matplotlib.lines import Line2D
        except ImportError as error:
            raise ValueError("PDF generation requires Matplotlib from tooling/requirements.txt") from error
        self.figure_type = Figure
        self.line_type = Line2D
        self.pdf = PdfPages(path, metadata={"Title": "gpu3GPPChan CI calibration, latency, memory and runtimes"})
        self.figure = None
        self.y = 0
        self.pages = 0

    def flush(self) -> None:
        if self.figure is not None:
            self.figure.text(.045, .026, "gpu3GPPChan | recorded CI artifacts", fontsize=8, color="#586c79")
            self.figure.text(.95, .026, str(self.pages+1), ha="right", fontsize=8, color="#586c79")
            self.pdf.savefig(self.figure)
            self.figure.clear()
            self.figure = None
            self.pages += 1

    def page(self) -> None:
        self.flush()
        self.figure = self.figure_type(figsize=(12, 8), facecolor="white")
        self.y = .94

    def text(self, text: str, heading: bool = False) -> None:
        size, step = (16, .035) if heading else (10, .024)
        width = 84 if heading else 125
        lines = textwrap.wrap(str(text), width=width) or [""]
        if self.figure is None or (heading and self.y < .16):
            self.page()
        if heading:
            self.y -= .015
        for line in lines:
            if self.y-step < .07:
                self.page()
            self.figure.text(.045, self.y, line, va="top", fontsize=size,
                             weight="bold" if heading else "normal", color="#18354d", parse_math=False, usetex=False)
            self.y -= step
        self.y -= .012

    def table(self, headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
        if not rows:
            self.text("No records available.")
            return
        units = [max(12, min(60, max(len(str(row[i])) for row in [headers, *rows]))) for i in range(len(headers))]
        widths = [.91*unit/sum(units) for unit in units]
        x_positions, current = [], .045
        for width in widths:
            x_positions.append(current)
            current += width
        line_height = .020

        def wrapped(values: Sequence[Any]) -> list[list[str]]:
            result = []
            for value, width in zip(values, widths):
                text = str(value)
                if len(text) > 600:
                    text = text[:570] + "... [full value in CSV/JSON]"
                result.append(textwrap.wrap(text, max(8, int((width*864-10)/(9*.65)))) or [""])
            return result

        def height(cells: Sequence[Sequence[str]]) -> float:
            return max(map(len, cells))*line_height + .014

        def draw(cells: Sequence[Sequence[str]], bold: bool = False) -> None:
            row_height = height(cells)
            for x, values in zip(x_positions, cells):
                self.figure.text(x, self.y, "\n".join(values), fontsize=9, va="top",
                                 weight="bold" if bold else "normal", color="#18354d", linespacing=1.25,
                                 parse_math=False, usetex=False)
            self.y -= row_height
            self.figure.add_artist(self.line_type(
                [.045, .955], [self.y+.005, self.y+.005], color="#d6e1e8", linewidth=.5,
                transform=self.figure.transFigure))

        header = wrapped(headers)
        if self.figure is None or self.y-height(header)-.07 < .07:
            self.page()
        draw(header, True)
        for row in rows:
            cells = wrapped(row)
            if self.y-height(cells) < .07:
                self.page()
                draw(header, True)
            draw(cells)
        self.y -= .02

    def blocks(self, blocks: Iterable[tuple[Any, ...]]) -> None:
        for block in blocks:
            kind = block[0].removeprefix("appendix_")
            if kind in ("heading", "text"):
                self.text(block[1], kind == "heading")
            elif kind == "table":
                self.table(block[1], block[2])

    def plot(self, plot: dict[str, Any]) -> None:
        from matplotlib.image import imread
        self.page()
        self.text(f"{plot['case']} / {plot['metric']} — {plot['status']}", True)
        axis = self.figure.add_axes([.035, .10, .93, .77])
        axis.imshow(imread(plot["path"]))
        axis.axis("off")

    def close(self) -> None:
        self.flush()
        self.pdf.close()


def write_pdf(report: dict[str, Any], output: Path, blocks: Sequence[tuple[Any, ...]]) -> int:
    writer = PdfReport(output / "gpu3gppchan_report.pdf")
    try:
        writer.blocks([block for block in blocks if not block[0].startswith("appendix_")])
        for plot in [*report["plots"], *report.get("scaling_plots", [])]:
            writer.plot(plot)
        writer.page()
        writer.blocks([block for block in blocks if block[0].startswith("appendix_")])
    finally:
        writer.close()
    return writer.pages


def bundle(results: Path, output: Path, log_path: Path) -> Path:
    archive_path = output / "gpu3gppchan_report_bundle.zip"
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(output.iterdir()):
            if path.is_file() and path.name in REPORT_FILES:
                archive.write(path, "report/" + path.name)
        for path in sorted(results.rglob("*")):
            if not path.is_file() or not path.resolve().is_relative_to(results) or path.is_relative_to(output):
                continue
            relative = path.relative_to(results)
            if any(part in ("work", "report-preview", "__pycache__") or part.startswith("h5.") for part in relative.parts):
                continue
            if path.suffix in (".log", ".json", ".jsonl", ".yaml", ".xml", ".tsv", ".png", ".patch", ".txt"):
                archive.write(path, "evidence/" + str(relative))
        if log_path.is_file() and not log_path.is_relative_to(results):
            archive.write(log_path, "evidence/run_cicd_all.log")
    return archive_path


def main(argv: Sequence[str] | None = None) -> int:
    started = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, help="default: <results>/report")
    parser.add_argument("--log", type=Path, help="optional complete console log; default: <results>/run_cicd_all.log")
    parser.add_argument("--thresholds", type=Path, help="override the recorded/current KS limits")
    parser.add_argument("--no-pdf", action="store_true", help="write HTML/Markdown/CSV/JSON without PDF rendering")
    parser.add_argument("--bundle", action="store_true", help="also ZIP reports and raw logs/plots; excludes H5 files")
    arguments = parser.parse_args(argv)
    results = arguments.results.resolve()
    if not results.is_dir():
        parser.error("--results must be an existing results directory")
    output = arguments.output_dir.resolve() if arguments.output_dir else results / "report"
    if output == results or results.is_relative_to(output):
        parser.error("--output-dir must be separate from, or a child of, --results")
    log_path = arguments.log.resolve() if arguments.log else results / "run_cicd_all.log"
    if arguments.log and not log_path.is_file():
        parser.error("--log must name an existing console log")
    if arguments.thresholds and not arguments.thresholds.is_file():
        parser.error("--thresholds must name an existing YAML file")
    report = collect(results, log_path, arguments.thresholds.resolve() if arguments.thresholds else None)
    output.mkdir(parents=True, exist_ok=True)
    if arguments.no_pdf:
        (output / "gpu3gppchan_report.pdf").unlink(missing_ok=True)
    if not arguments.bundle:
        (output / "gpu3gppchan_report_bundle.zip").unlink(missing_ok=True)
    report["scaling_plots"] = write_scaling_plots(report, output)
    blocks = sections(report)
    write_data(report, output)
    write_text_reports(report, output, blocks)
    pages = write_pdf(report, output, blocks) if not arguments.no_pdf else None
    hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in output.iterdir()
              if path.is_file() and path.name in REPORT_FILES and path.name != "manifest.json"}
    (output / "manifest.json").write_text(json.dumps({"overall": report["overall"], "pdf_pages": pages,
                                                      "case_count": len(report["cases"]), "calibration_metric_count": len(report["metrics"]),
                                                      "cdf_count": len(report["plots"]), "scaling_plot_count": len(report["scaling_plots"]), "latency_records": len(report["latency"]),
                                                      "memory_records": len(report["memory"]), "sha256": hashes}, indent=2) + "\n", encoding="utf-8")
    archive = bundle(results, output, log_path) if arguments.bundle else None
    print(f"Recorded run result: {report['overall']}; {len(report['cases'])} cases, {len(report['plots'])} CDFs")
    print(f"Report: {output}")
    if archive:
        print(f"Bundle: {archive}")
    print(f"Report generation time: {time.perf_counter()-started:.2f} s")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise SystemExit(f"ERROR: {error}") from error
