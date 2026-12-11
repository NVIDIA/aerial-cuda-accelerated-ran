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

# import numpy as np
from datetime import datetime
import shlex

from ..gpu_selection import client_device_environment


def configure(args, mig, mig_gpu, connections, command, vectors, mode, k, target):

    if args.is_no_mps:
        system = f"CUDA_DEVICE_MAX_CONNECTIONS={connections}"
    else:
        if args.mig is None:
            system = f"CUDA_MPS_PIPE_DIRECTORY=. CUDA_LOG_DIRECTORY=. CUDA_DEVICE_MAX_CONNECTIONS={connections}"
        else:
            system = f"CUDA_MPS_PIPE_DIRECTORY={mig_gpu} CUDA_LOG_DIRECTORY={mig_gpu} CUDA_DEVICE_MAX_CONNECTIONS={connections}"

    system = f"{client_device_environment(args, mig)} {system}"

    if args.pattern == "dddsu":
        if args.prach_tgt is not None:
            system = " ".join(
                [system, f"PRACH_TPC_MASK_LOW={format(args.prach_tgt,'#x')}"]
            )

    timestamp = "-".join(
        str(datetime.now()).split(".")[0].replace("-", ".").replace(":", ".").split()
    )
    if args.is_capture_via_nvtx:
        nsys_capture_range = " --capture-range=nvtx --nvtx-capture=CUPHY_PHY_CHANNELS"
    elif args.is_enable_nvprof:
        nsys_capture_range = " --capture-range=cudaProfilerApi"
    else:
        nsys_capture_range = ""
    if nsys_capture_range and args.capture_range_end:
        nsys_capture_range += f" --capture-range-end={args.capture_range_end}"
    nsys_export_sqlite = " --export sqlite" if args.is_enable_sqlite else ""

    # nsys (2026.x) only honors --capture-range=nvtx triggers on *registered* NVTX
    # strings by default. The testbench marks the scope with a plain
    # nvtxRangePush("CUPHY_PHY_CHANNELS") (unregistered ASCII string), which is traced
    # but ignored as a capture trigger -> nsys collects nothing and reports
    # "No reports were generated". Disabling register-only matching makes the plain
    # range trigger collection as intended.
    nsys_nvtx_env = (
        "NSYS_NVTX_PROFILER_REGISTER_ONLY=0 " if args.is_capture_via_nvtx else ""
    )

    try:
        from .._debug_mode_extensions import configure as configure_extension
    except ModuleNotFoundError as error:
        optional_module = f"{__package__.rsplit('.', 1)[0]}._debug_mode_extensions"
        if error.name != optional_module:
            raise
        extension_config = None
    else:
        extension_config = configure_extension("tdd_power", args, timestamp, k)

    if extension_config is not None:
        system = " ".join([system, extension_config.command])
    elif args.debug_mode in ("nsys", "nsys_simple"):
        # Absolute path, not a bare name: the profile runs under `sudo -n -E`, whose
        # secure_path discards the caller's PATH, so a bare name resolves to the system
        # install no matter how the caller set PATH up.
        nsys_bin = shlex.quote(getattr(args, "nsys_bin", None) or "nsys")
        nsys_gpu_metrics = ""
        if args.is_enable_gpu_metric or args.gpu_metric_set:
            nsys_gpu_metrics = (
                f" --gpu-metrics-devices {args.gpu}"
                f" --gpu-metrics-frequency {args.gpu_metrics_frequency}"
            )
            if args.gpu_metric_set:
                nsys_gpu_metrics += f" --gpu-metrics-set=file:{args.gpu_metric_set}"
        # nsys runs under `sudo -n -E` for GPU-metrics privilege (RmProfilingAdminOnly=1). Because the NFS
        # workspace is root_squash, it writes into a per-run PRIVATE temp dir (mktemp -d, mode 0700, random
        # name -- no predictable /tmp path or pre-created symlink); the report is moved back + removed below.
        system = " ".join(['__nsysdir="$(mktemp -d /tmp/nsys-XXXXXX)" || { echo "ERROR: mktemp -d failed for nsys output" >&2; exit 1; };', system])
        _rep = f"$__nsysdir/profiler-{str(k).zfill(2)}-{timestamp}"
        if args.debug_mode == "nsys":
            nsys_cuda_trace = "--trace cuda-sw,nvtx" if args.is_nsys_use_cuda_sw else "--trace cuda,nvtx"
            system = " ".join(
                [
                    system,
                    f"{nsys_nvtx_env}sudo -n -E {nsys_bin} profile --resolve-symbols=false -o {_rep} --cpuctxsw system-wide{nsys_export_sqlite} {nsys_cuda_trace} --cuda-graph-trace node{nsys_gpu_metrics}{nsys_capture_range}",
                ]
            )
        else:
            nsys_simple_trace = "-t cuda-sw" if args.is_nsys_use_cuda_sw else "-t cuda"
            if args.is_capture_via_nvtx:
                nsys_simple_trace += ",nvtx"
            system = " ".join(
                [
                    system,
                    f"{nsys_nvtx_env}sudo -n -E {nsys_bin} profile --resolve-symbols=false -o {_rep} -s none --cpuctxsw=none --cuda-event-trace=false {nsys_simple_trace}{nsys_gpu_metrics}{nsys_capture_range}",
                ]
            )
    else:
        raise NotImplementedError(f"Debug mode {args.debug_mode} is not supported")

    if args.numa is not None:
        system = " ".join(
            [system, f"numactl --cpunodebind={args.numa} --membind={args.numa}"]
        )

    if args.pattern == "dddsu":

        if extension_config is not None and extension_config.wraps_command:

            system = " ".join(
                [
                    system,
                    f'{command} "-i {vectors} -r 1 -w 10000 -u 3 -d 0 -m {mode} -P {args.iterations} -W {args.delay}',
                ]
            )

        else:

            system = " ".join(
                [
                    system,
                    f"{command} -i {vectors} -r 1 -w 10000 -u 3 -d 0 -m {mode} -P {args.iterations} -W {args.delay}",
                ]
            )

    else:
        patternUMode = 6 if args.pattern == "dddsuudddd_mMIMO" else 5

        if extension_config is not None and extension_config.wraps_command:

            system = " ".join(
                [
                    system,
                    f'{command} "-i {vectors} -r 1 -w 10000 -u {patternUMode} -d 0 -m {mode} -P {args.iterations} -W {args.delay}',
                ]
            )

        else:
            system = " ".join(
                [
                    system,
                    f"{command} -i {vectors} -r 1 -w 10000 -u {patternUMode} -d 0 -m {mode} -P {args.iterations} -W {args.delay}",
                ]
            )

        if args.is_pusch_cascaded:
            system = " ".join([system, "-B"])

        if args.is_pucch_cascaded:
            system = " ".join([system, "-A"])

    if args.is_ldpc_parallel:
        system = " ".join([system, "-K 1"])

    if not args.is_no_mps and args.is_prach and args.is_isolated_prach:
        system = " ".join([system, "--P"])

    if not args.is_no_mps and args.is_pdcch and args.is_isolated_pdcch:
        system = " ".join([system, "--Q"])

    if not args.is_no_mps and args.is_pucch and args.is_isolated_pucch:
        system = " ".join([system, "--X"])

    if args.is_groups_pdsch:
        system = " ".join([system, "--G"])
        if args.is_pack_pdsch:
            system = " ".join([system, "--b"])

    if args.is_groups_pusch:
        system = " ".join([system, "--g"])

    if not args.is_no_mps:
        flat_target = ",".join(map(str, target))
        system = " ".join([system, f"--M {flat_target}"])

    if args.is_2_cb_per_sm:
        system = " ".join([system, "-L"])

    if args.is_priority:
        system = " ".join([system, "-a"])

    if args.is_srs_isolate:
        system = " ".join([system, "--Z"])

    if args.is_ssb_isolate:
        system = " ".join([system, "--B"])
        
    if args.is_mac:
        system = " ".join([system, "--T"])

    if args.mac2 > 0:
        system = " ".join([system, "--V"])

    if args.is_mac_timer:
        system = " ".join([system, "--R"])
        
    if args.is_use_green_contexts:
        system = " ".join([system, "-n"])

    if getattr(args, "trt_chest_config", ""):
        system = " ".join([system, f"--E {shlex.quote(args.trt_chest_config)}"])

    if getattr(args, "bfw_ml_config", ""):
        system = " ".join([system, f"--F {shlex.quote(args.bfw_ml_config)}"])
        
    if not args.is_no_pusch:
        system = " ".join([system, "--U"])
  
    if not args.is_no_pdsch:
        system = " ".join([system, "--D"])
        
    if args.is_enable_nvprof:
        system = " ".join([system, "-v"])

    if getattr(args, "setup_level", None) is not None:
        system = " ".join([system, f"--setup-level {args.setup_level}"])

    if args.is_ref_check:
        system = " ".join([system, "-k --k -b --c PUSCH,PDSCH,PDCCH,PUCCH,SSB,DLBFW,ULBFW,CSIRS,PRACH,SRS"])

    if args.device_max_connections is not None:
        system = " ".join([system, f"--C {args.device_max_connections}"])

    if mig is None:
        system = " ".join([system, f">buffer-{str(k).zfill(2)}.txt"])
    else:
        system = " ".join([system, f">buffer-{mig_gpu}-{str(k).zfill(2)}.txt"])

    # Move nsys's report from the private temp dir into the working dir with `mv`, run as the invoking
    # user: the cross-filesystem move re-creates the files owned by that user (who CAN write the
    # root_squash NFS workspace), so no chown is needed; then the temp dir is removed. Exact extensions
    # only, symlinks skipped, and nsys's exit code is preserved so downstream error handling is unchanged.
    if args.debug_mode in ("nsys", "nsys_simple"):
        _rep = f"$__nsysdir/profiler-{str(k).zfill(2)}-{timestamp}"
        system = " ".join(
            [system, f'; __rc=$?; for _e in nsys-rep qdstrm sqlite; do _f="{_rep}.$_e"; [ -f "$_f" ] && [ ! -L "$_f" ] && mv -f "$_f" ./; done; rm -rf "$__nsysdir"; exit $__rc']
        )

    if extension_config is not None and extension_config.wraps_command:
        return system + '"'
    return system
