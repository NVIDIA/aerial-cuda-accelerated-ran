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

"""Resumable CPU/single-GPU/multi-GPU runner for native channel-error curves."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import multiprocessing as mp
import queue
import sys
import time
import traceback
from collections.abc import Callable, Generator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch

from aerial_lls import __version__

from .artifacts import (
    assemble_results,
    atomic_json,
    checkpoint_path,
    digest,
    publication_reservation,
    read_checkpoint,
    write_checkpoint,
)
from .config import CampaignConfig, canonical
from .measurement import CampaignMeasurement


def _sources() -> dict[str, str]:
    """Installed package content, indexed by portable package-relative names."""
    root = Path(__file__).resolve().parents[1]
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
        and "__pycache__" not in p.parts
        and (p.suffix == ".py" or "data" in p.relative_to(root).parts)
    }


def _devices(values: tuple[str, ...], config: CampaignConfig) -> tuple[str, ...]:
    devices = tuple(str(torch.device(v)) for v in values)
    devices = tuple(
        "cuda:0" if d == "cuda" else "cpu" if d == "cpu:0" else d for d in devices
    )
    if not devices or len(set(devices)) != len(devices):
        raise ValueError("devices must be a nonempty unique selection")
    kinds = {torch.device(d).type for d in devices}
    if kinds not in ({"cpu"}, {"cuda"}) or ("cpu" in kinds and len(devices) != 1):
        raise ValueError("use one CPU worker or one worker per CUDA device")
    if config.estimator_backend == "graph" and kinds != {"cuda"}:
        raise ValueError("graph execution requires CUDA")
    for device in devices:
        value = torch.device(device)
        if value.type == "cuda" and (
            not torch.cuda.is_available() or value.index >= torch.cuda.device_count()
        ):
            raise ValueError(f"unavailable CUDA device: {device}")
    return devices


@contextmanager
def _publication_lock(root: Path) -> Generator[None]:
    with publication_reservation(root, names=(), overwrite=True):
        lock = root / ".campaign.lock"
        try:
            lock.mkdir()
        except FileExistsError as error:
            raise FileExistsError(
                "campaign is locked; inspect active writers before removing .campaign.lock"
            ) from error
        try:
            yield
        finally:
            lock.rmdir()


def _reference_stack(config: CampaignConfig):
    """Identify optional numerical dependencies without importing them natively."""
    if config.backend != "gpu3gppchan" or not config.channel_model.startswith("uma"):
        return None
    from .channels import _wheel_identity

    return dict(
        gpu3gppchan=_wheel_identity(), cupy=importlib.metadata.version("cupy-cuda13x")
    )


def _manifest(
    config: CampaignConfig, chunk_size: int, devices: tuple[str, ...]
) -> dict[str, Any]:
    runtime: dict[str, Any] = dict(
        python=sys.version.split()[0],
        torch=str(torch.__version__),
        numpy=np.__version__,
        device_type=torch.device(devices[0]).type,
    )
    reference = _reference_stack(config)
    if reference is not None:
        runtime["reference_stack"] = reference
    if runtime["device_type"] == "cuda":
        runtime.update(
            cuda=torch.version.cuda,
            gpu_models=sorted({torch.cuda.get_device_name(d) for d in devices}),
        )
    manifest = dict(
        config.manifest(),
        checkpoint_chunk_drops=chunk_size,
        implementation_sha256=_sources(),
        runtime=runtime,
        producer=dict(
            name="aerial-lls",
            version=__version__,
            implementation_sha256=digest(_sources()),
        ),
    )
    manifest["identity"] = digest(manifest)
    return json.loads(canonical(manifest))


def _execute_jobs(device, config, identity, root, jobs):
    """Keep only the current group's prepared estimators and graphs alive."""
    current = None
    with ExitStack() as stack:
        for group, start, stop in jobs:
            if current != group:
                stack.close()
                measurement = stack.enter_context(
                    CampaignMeasurement(config, group, device)
                )
                current = group
            begin = time.perf_counter()
            rows, metadata = [], []
            for drop in range(start, stop):
                values, record = measurement.evaluate(drop)
                rows.extend(values)
                metadata.append(record)
            if torch.device(device).type == "cuda":
                torch.cuda.current_stream(device).synchronize()
            payload = dict(
                manifest_identity=identity,
                group=group.name,
                start=start,
                stop=stop,
                device=device,
                seconds=time.perf_counter() - begin,
                rows=rows,
                metadata=metadata,
                profiles=measurement.profiles(),
            )
            path = checkpoint_path(root, group, start, stop)
            write_checkpoint(path, payload)
            # Apply the same strict scientific/coverage checks to fresh and resumed records.
            read_checkpoint(path, config, group, start, stop, identity)
            yield dict(
                group=group.name, start=start, stop=stop, seconds=payload["seconds"]
            )


def _worker(device, config, manifest, root, tasks, completed):
    try:
        if _sources() != manifest["implementation_sha256"]:
            raise ValueError("worker source mismatch")
        if _reference_stack(config) != manifest["runtime"].get("reference_stack"):
            raise ValueError("worker reference dependency mismatch")
        if torch.device(device).type == "cuda":
            torch.cuda.set_device(device)

        def jobs():
            while True:
                job = tasks.get()
                if job is None:
                    return
                yield job

        for record in _execute_jobs(
            device, config, manifest["identity"], Path(root), jobs()
        ):
            completed.put(dict(status="ok", **record))
    except BaseException:
        completed.put(
            dict(status="failed", device=device, traceback=traceback.format_exc())
        )


def _receive_results(processes, completed, total, progress):
    received = 0
    while received < total:
        try:
            record = completed.get(timeout=1)
        except queue.Empty:
            if any(
                p.exitcode is not None and p.exitcode != 0 for p in processes
            ) or all(p.exitcode is not None for p in processes):
                raise RuntimeError(
                    "campaign worker exited before publishing all checkpoints"
                )
            continue
        if record["status"] != "ok":
            raise RuntimeError(record["traceback"])
        received += 1
        if progress:
            progress(
                f"{received}/{total} chunks: {record['group']} drops {record['start']}:{record['stop']}"
            )


def _parallel_jobs(devices, config, manifest, root, jobs, progress):
    context = mp.get_context("spawn")
    tasks, completed = context.Queue(), context.Queue()
    processes = [
        context.Process(
            target=_worker, args=(d, config, manifest, str(root), tasks, completed)
        )
        for d in devices
    ]
    try:
        for job in jobs:
            tasks.put(job)
        for _ in devices:
            tasks.put(None)
        for process in processes:
            process.start()
        _receive_results(processes, completed, len(jobs), progress)
        for process in processes:
            process.join(timeout=30)
            if process.exitcode != 0:
                raise RuntimeError(f"campaign worker exit {process.exitcode}")
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
            if process.pid is not None:
                process.join(timeout=10)
        # Failed/interrupted workers can leave more tasks than fit in the pipe.
        # Their abandoned feeder must not block interpreter shutdown.
        tasks.cancel_join_thread()
        completed.cancel_join_thread()
        tasks.close()
        completed.close()


def _prepare_manifest(root, manifest, resume):
    path = root / "manifest.json"
    if path.exists():
        if not resume:
            raise FileExistsError(
                "campaign exists; use --resume or a new output directory"
            )
        if json.loads(path.read_text(encoding="utf-8")) != manifest:
            raise ValueError(
                "campaign configuration/source/runtime mismatch; use a new output directory"
            )
    else:
        reservations = {root / ".campaign.lock", root / ".chest-publication.lock"}
        if resume or any(set(root.iterdir()) - reservations):
            raise ValueError(
                "resume requires a matching manifest; new campaigns require an empty output directory"
            )
        atomic_json(path, manifest)


def _pending_jobs(root, config, manifest, chunk_size):
    checkpoint_dir = root / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    jobs = []
    for group in config.groups():
        for start in range(0, config.drops, chunk_size):
            stop = min(start + chunk_size, config.drops)
            checkpoint = checkpoint_path(root, group, start, stop)
            if checkpoint.exists():
                read_checkpoint(
                    checkpoint, config, group, start, stop, manifest["identity"]
                )
            else:
                jobs.append((group, start, stop))
    return jobs


def run_campaign(
    config: CampaignConfig,
    output_dir: str | Path,
    *,
    devices: tuple[str, ...] = ("cpu",),
    chunk_size: int = 25,
    resume: bool = False,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Path]:
    """Generate declared curves and plain JSON with validated drop checkpoints.

    Resume requires identical physical settings, source/data contents, numerical
    runtime and chunk size. GPU worker IDs/count may change within the same
    runtime/GPU model. CPU and GPU RNG populations cannot be mixed. Existing
    output requires explicit resume; no output is overwritten by default.
    """
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    devices = _devices(devices, config)
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    begin = time.perf_counter()
    with _publication_lock(root):
        manifest = _manifest(config, chunk_size, devices)
        _prepare_manifest(root, manifest, resume)
        jobs = _pending_jobs(root, config, manifest, chunk_size)
        if len(devices) == 1:
            for index, record in enumerate(
                _execute_jobs(devices[0], config, manifest["identity"], root, jobs), 1
            ):
                if progress:
                    progress(
                        f"{index}/{len(jobs)} chunks: {record['group']} drops {record['start']}:{record['stop']}"
                    )
        elif jobs:
            _parallel_jobs(devices, config, manifest, root, jobs, progress)
        paths = assemble_results(root, config, manifest, chunk_size)
        atomic_json(
            root / "completion.json",
            dict(
                status="complete",
                manifest_identity=manifest["identity"],
                elapsed_seconds=time.perf_counter() - begin,
                executed_chunks=len(jobs),
                devices=devices,
            ),
        )
        return paths
