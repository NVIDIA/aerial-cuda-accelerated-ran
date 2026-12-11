# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import os
from uuid import UUID

from cuda.bindings import driver, runtime

from .FDD.run import run_FDD
from .TDD.run import run_TDD
from .gpu_selection import cuda_device_identity


def _cuda_device_ordinal(args):
    """Find the visible CUDA ordinal matching the selected physical GPU UUID."""
    err, = driver.cuInit(0)
    if err != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"CUDA initialization failed: {err}")
    err, device_count = driver.cuDeviceGetCount()
    if err != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"Failed to get device count: {err}")

    # Preserve command-generation mode's existing ordinal handling.
    if args.is_test:
        return 0 if device_count == 1 else args.gpu

    selected_uuid = cuda_device_identity(args)
    expected = UUID(selected_uuid.removeprefix("GPU-")).bytes
    for ordinal in range(device_count):
        err, device = driver.cuDeviceGet(ordinal)
        if err != driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"Failed to get device {ordinal}: {err}")
        err, device_uuid = driver.cuDeviceGetUuid(device)
        if err != driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"Failed to get UUID for device {ordinal}: {err}")
        if device_uuid.bytes == expected:
            return ordinal
    raise RuntimeError(
        f"Selected GPU {args.gpu} ({selected_uuid}) is not visible to CUDA. "
        "Check CUDA_VISIBLE_DEVICES and the container GPU configuration."
    )


def measure(base, args):

    if os.geteuid() == 0:
        sudo = ""
    else:
        sudo = "sudo "

    device_id = _cuda_device_ordinal(args)

    # Set the device
    err = runtime.cudaSetDevice(device_id)
    if err != (runtime.cudaError_t.cudaSuccess,):
        raise RuntimeError(f"Failed to set device {device_id}: {err}")

    # Get multiprocessor count (SM count)
    err, sms = runtime.cudaDeviceGetAttribute(runtime.cudaDeviceAttr.cudaDevAttrMultiProcessorCount, device_id)
    if err != runtime.cudaError_t.cudaSuccess:
        raise RuntimeError(f"Failed to get multiprocessor count: {err}")

    if args.is_power:
        if os.path.exists("power.txt"):
            os.remove("power.txt")

    try:

        if "FDD" in args.uc:
            run_FDD(args, sms)
        else:
            run_TDD(args, sms)

    finally:
        if not args.is_no_mps:
            # quit MPS server
            os.system(
                "if pgrep -f '(^|/)nvidia-cuda-mps-control -d$' >/dev/null; then "
                f"echo quit | CUDA_VISIBLE_DEVICES={cuda_device_identity(args)} "
                "CUDA_MPS_PIPE_DIRECTORY=. CUDA_LOG_DIRECTORY=. "
                "nvidia-cuda-mps-control; fi"
            )
        # no need to reset GPU
        # os.system(f"{sudo}nvidia-smi -i {args.gpu} -rgc")
