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

"""Device selection for clients of the benchmark's single-device MPS server."""

from argparse import Namespace
import csv
import re
import shlex
import subprocess


def query_gpu(index: int) -> tuple[str, str]:
    """Return the GPU UUID and name for an available nvidia-smi index.

    Args:
        index: nvidia-smi GPU index to resolve.

    Returns:
        The resolved (UUID, name) tuple.

    Raises:
        OSError: nvidia-smi cannot be started.
        subprocess.CalledProcessError: nvidia-smi exits with an error.
        ValueError: The requested GPU index is not available.
        RuntimeError: The GPU indexes, UUID, or name cannot be read from the output.
    """
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid,name", "--format=csv,noheader"],
        capture_output=True, text=True, check=True,
    )
    devices = {}
    for row in csv.reader(result.stdout.splitlines(), skipinitialspace=True):
        if len(row) != 3 or not row[0].strip().isdigit():
            raise RuntimeError("Could not read available GPU indexes from nvidia-smi")
        devices[int(row[0])] = (row[1].strip(), row[2].strip())
    if index not in devices:
        valid = ", ".join(str(device) for device in sorted(devices)) or "none"
        raise ValueError(f"GPU index {index} is not available; valid GPU indexes: {valid}")
    device_uuid, name = devices[index]
    if not re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", device_uuid) or not name:
        raise RuntimeError(f"Could not resolve GPU index {index} to one GPU UUID and name")
    return device_uuid, name


def cuda_device_identity(args: Namespace, mig: str | None = None) -> str:
    """Resolve the nvidia-smi index to a stable CUDA identity, once per run."""
    if args.mig is not None:
        return str(mig)
    # Command-only generation must also work on hosts without a GPU driver.
    if getattr(args, "is_test", False):
        return str(args.gpu)
    if not getattr(args, "gpu_uuid", None):
        args.gpu_uuid, _ = query_gpu(args.gpu)
    return args.gpu_uuid


def client_device_environment(args: Namespace, mig: str | None) -> str:
    """Select an MPS-local ordinal, or a physical device when no daemon runs."""
    daemon_running = not args.is_no_mps and (
        not args.is_use_green_contexts or args.is_enable_mps_for_green_contexts
    )
    # Match run.py's daemon policy: its one selected GPU is remapped to device 0.
    device = "0" if daemon_running else cuda_device_identity(args, mig)
    return f"CUDA_VISIBLE_DEVICES={shlex.quote(device)}"
