#!/usr/bin/env python3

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

"""Live warp-stall PC-sampling pass (CUPTI continuous PC sampling).

Why this exists
---------------
Nsight Systems (verified on 2026.2.1) has **no GPU PC-sampling / warp-stall CLI
option** -- ``nsys profile`` only samples the fixed device-wide GPU-metric sets,
and the 17 warp-stall reasons (``smsp__average_warps_issue_stalled_*``) are
PerfWorks ratios that only Nsight Compute computes, *per kernel, serialized, in
isolation*. The deployed PHY runs all channels concurrently under oversubscribed
MPS, so the NCU stall mix is a counterfactual, not the live picture.

CUPTI **continuous PC sampling** closes that gap: a sampler injected into the
live process via ``CUDA_INJECTION64_PATH`` periodically captures warp PCs + stall
reasons across the *whole concurrent run* without replaying or serializing
kernels. This wraps the CUPTI sample shipped with CUDA
(``$CUDA/extras/CUPTI/samples/pc_sampling_continuous`` +
``pc_sampling_utility``): build it once, inject it around the live workload, then
decode the per-context binary dumps into ``pcsampling_stalls.csv`` (schema:
``reason,samples``) which ``utilization_analyzer.py`` folds into each load point as
``live_stall_breakdown`` / ``live_stall_memory_pct`` alongside the NCU
(isolated) ``stall_breakdown``.

This runs ONLY on the GPU host (needs the CUDA toolkit + CUPTI samples + the
workload). It is intentionally a thin, well-isolated wrapper so the one
host-specific step that may need tweaking per CUPTI version -- decoding the
sampler's binary output (``decode_to_csv``) -- is in one place.

Usage
-----
    # one-time build of the sampler (.so) + the decode utility
    python3 -m gpu_perf_profile.capture.pc_sampling_pass --build

    # per cell: run the live workload under the injected sampler + decode
    python3 -m gpu_perf_profile.capture.pc_sampling_pass run \
        --workload '<the same measure.py/testbench invocation used for pass1>' \
        --out-dir runs/<run>/<cells>C        # writes pcsampling_stalls.csv

Caveats (surfaced, not hidden): PC sampling is *statistical* and adds some warp
perturbation (far less than NCU replay); attribution under CUDA graphs +
oversubscribed MPS should be validated on the host; it is an extra pass that
competes with the 200 kHz metric passes for capture time. The headline
conclusion does not depend on it (see docs/methodology_measurement.md sec 3.2).
"""
from __future__ import annotations
if not __package__:
    raise SystemExit('run this as a module, from the tool directory: '
                     'PYTHONPATH=.. python3 -m gpu_perf_profile.capture.pc_sampling_pass')

import argparse
import csv
import glob
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .. import _layout
_HERE = Path(__file__).resolve().parent
# Where we build the CUPTI samples (writable; the toolkit tree usually is not).
_BUILD_DIR = Path(_layout.cache_dir(".pcsampling_build"))
_STALL_CSV = "pcsampling_stalls.csv"

# Canonical stall-reason taxonomy used by utilization_analyzer (_NCU_STALL_REASONS).
# CUPTI PC-sampling reason names vary by version ("long_scoreboard",
# "stalled_long_scoreboard", "smsp__pcsamp_..._long_scoreboard", etc.), so we
# normalise by substring match to these canonical keys.
_CANON_REASONS: Tuple[str, ...] = (
    "long_scoreboard", "short_scoreboard", "mio_throttle", "lg_throttle",
    "tex_throttle", "math_pipe_throttle", "barrier", "membar", "drain",
    "no_instruction", "dispatch_stall", "branch_resolving", "sleeping",
    "misc", "wait", "not_selected", "selected",
)
# Aliases / spelling variants seen across CUPTI versions -> canonical key.
_REASON_ALIASES: Dict[str, str] = {
    "no_instructions": "no_instruction",
    "imc_miss": "long_scoreboard",      # constant-cache miss ~ memory wait
    "lg_throttle": "lg_throttle",
    "selected": "selected",
    "not_selected": "not_selected",
}


# --------------------------------------------------------------------------- #
# Toolkit / CUPTI discovery
# --------------------------------------------------------------------------- #
def _cuda_home() -> Path:
    for env in ("CUDA_HOME", "CUDA_PATH"):
        v = os.environ.get(env)
        if v and Path(v).is_dir():
            return Path(v)
    def _version(p: Path) -> Tuple[int, ...]:
        tail = p.name[len("cuda-"):]
        return tuple(int(x) for x in tail.split(".")) if all(
            x.isdigit() for x in tail.split(".")) else ()
    versioned = sorted((p for p in Path("/usr/local").glob("cuda-*") if _version(p)),
                       key=_version, reverse=True)
    for c in [Path("/usr/local/cuda"), *versioned]:
        if c.is_dir():
            return c
    raise SystemExit("Could not find the CUDA toolkit. Set CUDA_HOME.")


def _cupti_samples_dir(cuda: Path) -> Path:
    d = cuda / "extras" / "CUPTI" / "samples"
    if not d.is_dir():
        raise SystemExit(f"CUPTI samples not found under {d}")
    return d


def _cupti_common_dir(cuda: Path) -> Path:
    """The CUPTI samples ``common`` dir (helper_cupti.h etc.)."""
    d = _cupti_samples_dir(cuda) / "common"
    if not d.is_dir():
        raise SystemExit(f"CUPTI samples common dir not found under {d}")
    return d


def _find_under(cuda: Path, rel_candidates: List[str], marker: str) -> \
        Optional[Path]:
    """First of ``cuda/<rel>`` that contains ``marker`` (supports a ``*`` glob
    segment in the relative path, e.g. ``targets/*/include`` for the CUDA 13
    ``targets/<arch>-linux`` layout)."""
    for rel in rel_candidates:
        if "*" in rel:
            for p in sorted(cuda.glob(rel)):
                if (p / marker).exists():
                    return p
        else:
            p = cuda / rel
            if (p / marker).exists():
                return p
    return None


def _cupti_include_dir(cuda: Path) -> Path:
    """Dir holding cupti_pcsampling.h. CUDA <=12 ships it under
    ``extras/CUPTI/include``; CUDA 13 moved it to ``targets/<arch>/include``."""
    d = _find_under(cuda, ["extras/CUPTI/include", "targets/*/include",
                           "include"], "cupti_pcsampling.h")
    if d is None:
        raise SystemExit(
            "Could not find cupti_pcsampling.h (CUPTI headers) under "
            f"{cuda}. Set CUDA_HOME to a toolkit that ships CUPTI dev headers.")
    return d


def _main_include_dir(cuda: Path) -> Path:
    """Dir holding cuda.h (driver API header)."""
    d = _find_under(cuda, ["include", "targets/*/include"], "cuda.h")
    return d if d is not None else cuda / "include"


def _cupti_lib_dirs(cuda: Path) -> List[str]:
    """Runtime/link dirs that actually contain libcupti / libpcsamplingutil."""
    cands = [cuda / "extras" / "CUPTI" / "lib64",
             cuda / "extras" / "CUPTI" / "lib", cuda / "lib64"]
    cands += sorted(cuda.glob("targets/*/lib"))
    out: List[str] = []
    for p in cands:
        if p.is_dir() and (list(p.glob("libcupti.so*"))
                           or list(p.glob("libpcsamplingutil.so*"))):
            out.append(str(p))
    # Fall back to any lib dir if none matched the marker libs.
    if not out:
        out = [str(p) for p in cands if p.is_dir()]
    return out


def _cuda_stub_dir(cuda: Path) -> Optional[str]:
    """Dir holding the libcuda.so link stub (for ``-lcuda`` at build time)."""
    for p in sorted(cuda.glob("targets/*/lib/stubs")) + \
            [cuda / "lib64" / "stubs", cuda / "compat"]:
        if p.is_dir() and (p / "libcuda.so").exists():
            return str(p)
    return None


# --------------------------------------------------------------------------- #
# Source patch: make injection work under MPS (lazy in-app enable)
# --------------------------------------------------------------------------- #
# The shipped pc_sampling_continuous sample enables PC sampling from the
# CUPTI_CBID_RESOURCE_CONTEXT_CREATED resource callback. That callback NEVER fires
# in an MPS client, because under MPS the client's CUDA contexts are created and
# executed inside the MPS server and proxied -- so the injector never learns which
# context to enable on, and its launch callback then aborts with
# "Context not found in map" (or a forced enable returns
# CUPTI_ERROR_NOT_INITIALIZED). This patch makes the sampler robust to that: enable
# lazily on the first kernel-launch callback for an as-yet-unknown context, make every
# per-context enable NON-FATAL (a context that cannot be enabled is dropped, not
# exit()ed), and guard the module/destroy handlers against contexts we never enabled.
#
# IMPORTANT (runtime finding, RTX PRO 4500 Blackwell / CUDA 13.x, cuPHY testbench):
# this approach collects ZERO samples on the cuPHY workload and the pass is therefore
# DEFAULT-OFF (see experiments/experiment.du.gb203-rtxpro4500.72a.json -> pc_sampling.enabled=false; the live
# memory-wait story is sourced from nsys gpu-metrics instead -- the memory-contention
# index + 3-way execution-regime decomposition -- and per-reason warp-stall attribution
# from the NCU isolated pass). Confirmed by injected runtime logs across 6 runs:
#   * The cuPHY binary IS injected, creates exactly one CUcontext, and PC sampling is
#     successfully enabled on it; cuPHY's modules load on that same context.
#   * Our CUPTI subscriber receives ONLY RESOURCE callbacks (CONTEXT_CREATED,
#     MODULE_LOADED) -- never a single DRIVER_API or RUNTIME_API launch callback, even
#     after subscribing cuLaunchKernel(Ex)/cuGraphLaunch(WithArguments) and the runtime
#     cudaLaunchKernel(ExC)/cudaGraphLaunch. cuPHY launches through CUDA's internal /
#     device-graph path (the CUPTI_ACTIVITY_KIND_INTERNAL_LAUNCH_API its own
#     cupti_helper.cpp handles), invisible to the Callback API -> lazy-enable never fires.
#   * The one enabled context collects no samples: under green contexts the kernels run
#     on green-derived sub-contexts that never fire CONTEXT_CREATED; under MPS they run
#     in the nvidia-cuda-mps-server process the in-process injector never enters.
# cuPHY's documented CUPTI-under-MPS success uses the ACTIVITY API (records are proxied
# to the client); PC sampling is a different subsystem that samples SMs where the work
# physically executes, so that success does not transfer. The patch is retained (correct
# and non-crashing) for future workloads/GPUs whose launches DO surface to the Callback
# API; re-enable via pc_sampling.enabled=true to use it.
#
# CORRECTION (2026-09-09, RTX 5080 / GB203, CUDA 13.3) -- the two causes above were
# recorded as a pair and were never separated. Separating them
# shows only ONE of them blocks, and it is not the one the text emphasises:
#   * MPS does NOT block PC sampling. An in-app probe holding its own context handle
#     collects 337 PCs / 10.16M samples as a verified MPS client -- MPS server log shows
#     the client connected and ACTIVE -- matching its non-MPS baseline. The "kernels run
#     inside nvidia-cuda-mps-server" reasoning is true of the INJECTION model only.
#   * ENABLING ON A GREEN-DERIVED CONTEXT blocks it. cuptiPCSamplingEnable succeeds and
#     all 36 stall reasons come back, but cuptiPCSamplingGetData returns
#     CUPTI_ERROR_UNKNOWN (999) and cuptiPCSamplingDisable then HANGS. That last part
#     matters operationally: enabling on a green context can wedge the run at exit.
#     Corroborated by CUPTI 13.3 itself, which documents green-context support for the
#     RANGE PROFILER only (cupti_range_profiler.h has a green-context device-partition
#     API; cupti_pcsampling.h never mentions green contexts).
#
# FURTHER CORRECTION (same day): "green contexts block it" was itself too broad, drawn
# from a probe that only ever enabled ON the green handle. Enabling on the PRIMARY
# context while the work runs on a 24-of-48-SM green partition collects 9.09M samples
# and exits cleanly (probe_inapp_greenctx.cu mode=primary, reproduced twice; the green
# mode failed and had to be SIGKILLed twice). So the primary-context sampler already
# covers the SMs a green context is carved out of, and green partitioning is NOT an
# obstacle as long as nothing enables on the green handle -- which is what patch (7)
# guarantees. This makes use_green_contexts:true a usable configuration, and a useful
# one: it drops MPS while KEEPING the SM caps, unlike disabling sm_allocation.
#
# Without MPS / on a normal in-process launch path, CONTEXT_CREATED sets the context up
# first and the lazy path is a no-op. Exit-time flushing (AtExitHandler) already iterates
# every context in g_contextInfoMap, so no extra teardown handling is needed.
# Idempotence marker. It must name something inserted by the LAST patch applied, not the
# first: with an early marker, adding a patch to this file silently no-ops against a tree
# already patched by an older version, and the build succeeds while quietly producing the
# old sampler. That happened once -- patch (6) was skipped and only caught by grepping the
# generated source. Re-point this whenever the patch set grows.
# Idempotency marker: must name a symbol introduced by the NEWEST patch, otherwise a tree
# patched by an older revision looks done and the new patch is silently skipped.
_LAZY_MARKER = "PCS_DEFER_DISABLE"
# Symbols from earlier patch revisions. Their presence without _LAZY_MARKER means the
# build dir holds a stale patched source whose anchors are already consumed, so patching
# in place would half-apply. Say so instead of failing quietly.
_STALE_MARKERS = ("pcs_is_primary_ctx", "pcs_attach_watch", "pcs_enable_ctx")

# (1) Insert the in-app setup helper just before CallbackHandler().
_LAZY_HELPER_ANCHOR = (
    "void CallbackHandler(\n"
    "    void *pUserdata,\n"
    "    CUpti_CallbackDomain domain,\n"
    "    CUpti_CallbackId callbackId,\n"
    "    void *pCallbackData)\n"
    "{"
)
_LAZY_HELPER_BLOCK = """// In-app PC-sampling setup for a single context (MPS-compatible path). Under MPS the
// client's contexts are created server-side and CUPTI_CBID_RESOURCE_CONTEXT_CREATED
// never fires in the client, so we set sampling up lazily on the first kernel launch
// (a DRIVER_API/RUNTIME_API callback that fires in-process). Enabling/configuring PC
// sampling on a context handle we already hold works under MPS. Idempotent.
#include <set>
#include <ctime>
#include <unistd.h>

// Enable PC sampling on a context handle the process already holds (MPS-safe, mirrors
// cuPHY's cupti_helper.cpp). Returns the CUptiResult so callers can drop a context that
// cannot be enabled (e.g. CUPTI_ERROR_NOT_INITIALIZED) instead of aborting the whole run.
static CUptiResult pcs_enable_ctx(CUcontext ctx)
{
    CUpti_PCSamplingEnableParams en = {};
    en.size = CUpti_PCSamplingEnableParamsSize;
    en.ctx = ctx;
    return cuptiPCSamplingEnable(&en);
}

// Is this the device primary context? Used to keep the injector off green-derived
// contexts, which hang on disable (pc_sampling_pass.py patch (7)). Returns true when the
// answer is unknowable so an unrecognised context is still sampled.
static bool pcs_is_primary_ctx(CUcontext ctx)
{
    const char *devEnv = getenv("PCS_ATTACH_DEVICE");
    int devOrd = devEnv ? atoi(devEnv) : 0;
    CUdevice dev;
    if (cuDeviceGet(&dev, devOrd) != CUDA_SUCCESS)
    {
        return true;
    }
    unsigned int flags = 0;
    int active = 0;
    if (cuDevicePrimaryCtxGetState(dev, &flags, &active) != CUDA_SUCCESS || !active)
    {
        // No primary context to compare against yet.
        return true;
    }
    CUcontext prim = NULL;
    if (cuDevicePrimaryCtxRetain(&prim, dev) != CUDA_SUCCESS)
    {
        return true;
    }
    // Balance the retain: it is already active, so this cannot tear it down.
    cuDevicePrimaryCtxRelease(dev);
    return (prim == ctx);
}

static void
SetupContextForSampling(CUcontext context)
{
    if (!context)
    {
        return;
    }

    g_contextInfoMutex.lock();
    if (g_contextInfoMap.find(context) != g_contextInfoMap.end())
    {
        g_contextInfoMutex.unlock();
        return;
    }
    ContextInfo *pContextInfo = (ContextInfo *)calloc(1, sizeof(ContextInfo));
    MEMORY_ALLOCATION_CALL(pContextInfo);
    g_contextInfoMap.insert(std::make_pair(context, pContextInfo));
    g_contextInfoMutex.unlock();

    // Non-fatal enable: drop a context that fails instead of exit().
    if (pcs_enable_ctx(context) != CUPTI_SUCCESS)
    {
        g_contextInfoMutex.lock();
        std::map<CUcontext, ContextInfo*>::iterator _it = g_contextInfoMap.find(context);
        if (_it != g_contextInfoMap.end()) { free(_it->second); g_contextInfoMap.erase(_it); }
        g_contextInfoMutex.unlock();
        return;
    }

    ConfigureActivity(context);

    g_circularBufferMutex.lock();
    if (!g_allocatedCircularBuffers)
    {
        PreallocateBuffersForRecords();
        g_allocatedCircularBuffers = true;
    }
    g_circularBufferMutex.unlock();

    g_running = true;
}

void CallbackHandler(
    void *pUserdata,
    CUpti_CallbackDomain domain,
    CUpti_CallbackId callbackId,
    void *pCallbackData)
{"""

# (2) In the launch callback, lazily set up the context instead of aborting.
_LAZY_LAUNCH_ANCHOR = """                        std::map<CUcontext, ContextInfo*>::iterator contextStateMapItr = g_contextInfoMap.find(pCallbackInfo->context);
                        if (contextStateMapItr == g_contextInfoMap.end())
                        {
                            std::cout << "Error: Context not found in map." << std::endl;
                            exit(EXIT_FAILURE);
                        }"""
_LAZY_LAUNCH_BLOCK = """                        std::map<CUcontext, ContextInfo*>::iterator contextStateMapItr = g_contextInfoMap.find(pCallbackInfo->context);
                        if (contextStateMapItr == g_contextInfoMap.end())
                        {
                            // MPS / late-attach: no CONTEXT_CREATED callback fired for this
                            // context (under MPS contexts are created server-side), so set up
                            // in-app PC sampling now, on first launch.
                            SetupContextForSampling(pCallbackInfo->context);
                            contextStateMapItr = g_contextInfoMap.find(pCallbackInfo->context);
                            if (contextStateMapItr == g_contextInfoMap.end())
                            {
                                // setup did not register the context; skip this launch
                                // rather than aborting the whole workload.
                                break;
                            }
                        }"""


# (3) cuPHY on CUDA 13 launches kernels via the MODERN driver APIs (cuLaunchKernelEx /
# cuGraphLaunchWithArguments). The upstream sample only handles/subscribes the legacy
# launch CBIDs, so neither the launch callback nor the lazy enable ever fires for the
# context cuPHY actually runs on -> zero PC samples. Add the Ex CBIDs to both the
# handler case-list and the subscription list.
_EX_CASE_ANCHOR = (
    "                case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz:\n"
    "                case CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch:"
)
_EX_CASE_BLOCK = (
    "                case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz:\n"
    "                case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx:\n"
    "                case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz:\n"
    "                case CUPTI_DRIVER_TRACE_CBID_cuGraphLaunchWithArguments:\n"
    "                case CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch:"
)
_EX_SUBSCRIBE_ANCHOR = (
    "        CUPTI_API_CALL(cuptiEnableCallback(1, subscriber, CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz));\n"
    "        CUPTI_API_CALL(cuptiEnableCallback(1, subscriber, CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch));"
)
_EX_SUBSCRIBE_BLOCK = (
    "        CUPTI_API_CALL(cuptiEnableCallback(1, subscriber, CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz));\n"
    "        CUPTI_API_CALL(cuptiEnableCallback(1, subscriber, CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx));\n"
    "        CUPTI_API_CALL(cuptiEnableCallback(1, subscriber, CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz));\n"
    "        CUPTI_API_CALL(cuptiEnableCallback(1, subscriber, CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphLaunchWithArguments));\n"
    "        CUPTI_API_CALL(cuptiEnableCallback(1, subscriber, CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch));"
)


# (4) cuPHY launches kernels via the CUDA RUNTIME (cudaLaunchKernel/ExC/cudaGraphLaunch),
# whose internal driver launches do NOT surface as interceptable DRIVER_API callbacks
# (confirmed at runtime: only RESOURCE callbacks reach our subscriber, never DRIVER_API).
# So the lazy enable must also trigger from RUNTIME_API launch callbacks, which DO fire.
_RT_SUBSCRIBE_ANCHOR = (
    "        CUPTI_API_CALL(cuptiEnableCallback(1, subscriber, CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernelMultiDevice));\n"
    "        // Subscribe for module and context callbacks."
)
_RT_SUBSCRIBE_BLOCK = (
    "        CUPTI_API_CALL(cuptiEnableCallback(1, subscriber, CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernelMultiDevice));\n"
    "        // RUNTIME_API launch callbacks (cuPHY launches via the runtime, not the driver API).\n"
    "        CUPTI_API_CALL(cuptiEnableCallback(1, subscriber, CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000));\n"
    "        CUPTI_API_CALL(cuptiEnableCallback(1, subscriber, CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_ptsz_v7000));\n"
    "        CUPTI_API_CALL(cuptiEnableCallback(1, subscriber, CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_v11060));\n"
    "        CUPTI_API_CALL(cuptiEnableCallback(1, subscriber, CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_ptsz_v11060));\n"
    "        CUPTI_API_CALL(cuptiEnableCallback(1, subscriber, CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_v10000));\n"
    "        CUPTI_API_CALL(cuptiEnableCallback(1, subscriber, CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_ptsz_v10000));\n"
    "        // Subscribe for module and context callbacks."
)
# Add a RUNTIME_API domain case in CallbackHandler that lazily enables PC sampling on the
# launching context (idempotent; SetupContextForSampling no-ops if already enabled).
_RT_CASE_ANCHOR = (
    "        case CUPTI_CB_DOMAIN_DRIVER_API:\n"
    "        {\n"
    "            const CUpti_CallbackData *pCallbackInfo = (CUpti_CallbackData *)pCallbackData;"
)
_RT_CASE_BLOCK = (
    "        case CUPTI_CB_DOMAIN_RUNTIME_API:\n"
    "        {\n"
    "            const CUpti_CallbackData *pRtInfo = (CUpti_CallbackData *)pCallbackData;\n"
    "            if (pRtInfo->callbackSite == CUPTI_API_EXIT && pRtInfo->context)\n"
    "            {\n"
    "                SetupContextForSampling(pRtInfo->context);\n"
    "            }\n"
    "        }\n"
    "        break;\n"
    "        case CUPTI_CB_DOMAIN_DRIVER_API:\n"
    "        {\n"
    "            const CUpti_CallbackData *pCallbackInfo = (CUpti_CallbackData *)pCallbackData;"
)


# (6) Stop waiting to be told about a context.
#
# Patches (1)-(4) all hang off a callback: CONTEXT_CREATED, or a driver/runtime launch.
# On cuPHY none of them arrive: the runtime logs show no DRIVER_API/RUNTIME_API launch
# callback ever fires (its launches go through CUDA's internal/device-graph path), so the
# sampler is never enabled and the run yields zero samples. Probing that directly
# showed the enable itself is fine under MPS: a process that simply
# holds a context handle collects 10.16M samples as a verified MPS client. The missing
# piece is only the handle.
#
# Note this is deliberately NOT justified by "CONTEXT_CREATED never fires under MPS",
# which was the original reasoning and is false: the _victim control run collected a full
# set of samples as an MPS client with this path disabled (PCS_ATTACH=0), i.e. purely via
# CONTEXT_CREATED. The justification is only that cuPHY's launch path is invisible to the
# Callback API, so not depending on callbacks at all is strictly more robust.
#
# So take it directly. A watcher thread waits for the application to bring a primary
# context up and then enables on it, with no callback involved. It waits for the context
# to be ACTIVE rather than retaining unconditionally, because cuDevicePrimaryCtxRetain
# would otherwise CREATE a context the app never asked for and we would enable sampling on
# something no kernel ever runs in -- which is indistinguishable from today's failure.
#
# Bounded, so a workload that never creates a context cannot leave a thread spinning for
# the life of the process. PCS_ATTACH_DEVICE selects the device (default 0);
# PCS_ATTACH=0 disables the whole path to recover the pure callback behaviour.
_ATTACH_ANCHOR = (
    "        g_initializedInjection = true;\n"
    "    }"
)
_ATTACH_BLOCK = """        // Callback-independent attach: see comment in pc_sampling_pass.py, patch (6).
        if (!getenv("PCS_ATTACH") || atoi(getenv("PCS_ATTACH")) != 0)
        {
            std::thread(pcs_attach_watch).detach();
        }

        g_initializedInjection = true;
    }"""

_ATTACH_HELPER_ANCHOR = "static void\nSetupContextForSampling(CUcontext context)"
_ATTACH_HELPER_BLOCK = """// Wait for the application's primary context to become ACTIVE, then enable PC sampling on
// it without a callback. cuPHY's launch path raises no Callback API launch callback at all
// (see pc_sampling_pass.py patch (6)), so not depending on callbacks is the robust way for
// the injector to learn the handle. Deliberately does NOT retain an inactive context:
// doing so would create one the application never used.
// The primary context is also the RIGHT context to pick, not merely an available one:
// enabling on a green-derived context hangs, while the primary-context sampler observes
// green-partition work anyway (patch (7)).
static void SetupContextForSampling(CUcontext context);

static void pcs_attach_watch()
{
    const char *devEnv = getenv("PCS_ATTACH_DEVICE");
    int devOrd = devEnv ? atoi(devEnv) : 0;
    const char *toEnv = getenv("PCS_ATTACH_TIMEOUT_S");
    int timeoutS = toEnv ? atoi(toEnv) : 120;
    if (timeoutS <= 0) timeoutS = 120;

    // cuInit is idempotent and the application calls it anyway; without it cuDeviceGet
    // fails and the watcher can never see the context.
    if (cuInit(0) != CUDA_SUCCESS)
    {
        std::cout << "[pcs-attach] cuInit failed; not attaching" << std::endl;
        return;
    }

    const int sleepUs = 20000;
    const long iters = (long)timeoutS * 1000000L / sleepUs;
    for (long i = 0; i < iters; ++i)
    {
        CUdevice dev;
        if (cuDeviceGet(&dev, devOrd) == CUDA_SUCCESS)
        {
            unsigned int flags = 0;
            int active = 0;
            if (cuDevicePrimaryCtxGetState(dev, &flags, &active) == CUDA_SUCCESS && active)
            {
                CUcontext ctx = NULL;
                if (cuDevicePrimaryCtxRetain(&ctx, dev) == CUDA_SUCCESS && ctx)
                {
                    std::cout << "[pcs-attach] primary context active on device "
                              << devOrd << "; enabling PC sampling without a callback"
                              << std::endl;
                    SetupContextForSampling(ctx);
                    return;
                }
            }
        }
        usleep(sleepUs);
    }
    std::cout << "[pcs-attach] no active primary context on device " << devOrd
              << " within " << timeoutS << "s; giving up" << std::endl;
}

static void
SetupContextForSampling(CUcontext context)"""


# (7) Never enable on a green-derived context.
#
# Enabling PC sampling ON a green-derived CUcontext fails CUPTI_ERROR_UNKNOWN at
# cuptiPCSamplingGetData and then hangs in cuptiPCSamplingDisable, so a run that does it
# has to be SIGKILLed. Enabling on the device PRIMARY context instead samples the same
# work: an in-app probe, mode=primary, collects 9.09M samples
# from kernels running on a 24-of-48-SM green partition. So the primary-context sampler
# already covers the SMs a green context is carved out of, and there is never a reason to
# touch the green handle. Reproduced twice each way.
#
# This matters because patches (1)-(4) enable on whatever context a callback hands them.
# With cuBB's use_green_contexts:true that can be a green-derived handle, which would turn
# a working run into a hang. The guard confines the injector to the primary context, which
# is also what patch (6) attaches to.
#
# DEFAULT OFF, which is a reversal from when this was written. Two runs since then show
# the rule would cost more than it buys:
#   * It never fires. Neither the MPS run nor the green-context run ever offered the
#     injector a non-primary context, so it prevented nothing -- in particular it is NOT
#     what stands between us and the green-context hang, which happens in teardown of a
#     context we did enable.
#   * It would block the contexts we most need. cuPHY does not run its kernels in the
#     device primary context: patch (6) attaches there, sampling is enabled successfully,
#     and the run still decodes ZERO samples (verified 2026-09-09 on the deployed MPS
#     config). Whatever contexts cuPHY does use are non-primary, so a primary-only rule
#     is pointed at exactly the wrong set.
# Kept because the green-handle hang it describes is real and may surface once the
# teardown defect is fixed and more contexts reach the injector. PCS_PRIMARY_ONLY=1
# turns it on.
#
# Allow when the primary context cannot be identified or is not yet up, rather than
# refusing: an un-enabled context collects nothing, which is the failure we are trying to
# get out of.
_GREENGUARD_ANCHOR = """    if (!context)
    {
        return;
    }

    g_contextInfoMutex.lock();"""
_GREENGUARD_BLOCK = """    if (!context)
    {
        return;
    }

    // Green-context guard, OPT-IN: see comment in pc_sampling_pass.py, patch (7).
    if (getenv("PCS_PRIMARY_ONLY") && atoi(getenv("PCS_PRIMARY_ONLY")) != 0
        && !pcs_is_primary_ctx(context))
    {
        std::cout << "[pcs] skipping non-primary context " << context
                  << " (PCS_PRIMARY_ONLY): enabling on a green-derived context hangs in "
                  << "cuptiPCSamplingDisable, and the primary-context sampler already "
                  << "covers its SMs" << std::endl;
        return;
    }

    g_contextInfoMutex.lock();"""


# (8) Optionally skip cuptiPCSamplingDisable inside the context-destroy callback.
#
# With cuBB's use_green_contexts:true the workload deadlocks. gdb on the hung process
# (11 threads, all waiting) puts the main thread here:
#
#   cuptiPCSamplingDisable  <- libcupti
#   CallbackHandler         <- our injected handler
#   [4 frames of libcupti]  <- CUPTI dispatching the resource callback
#
# i.e. the handler re-enters CUPTI from inside a CUPTI callback dispatch and blocks on a
# lock the dispatch already holds. The drain loop above it completed, so it is the disable
# specifically. This is the shipped sample's own design and it survives the MPS
# configuration -- which never destroys the enabled context mid-run -- so it only shows up
# once something actually tears a sampled context down.
#
# Gated OFF by default: the drained data is already queued by this point, but skipping the
# disable leaves it to AtExitHandler, and whether CUPTI tolerates that for a context that
# is mid-destruction is exactly what needs measuring. PCS_DEFER_DISABLE=1 to try it.
_NODISABLE_ANCHOR = """                    CUpti_PCSamplingDisableParams pcSamplingDisableParams = {};
                    pcSamplingDisableParams.size = CUpti_PCSamplingDisableParamsSize;
                    pcSamplingDisableParams.ctx = pResourceData->context;
                    CUPTI_API_CALL(cuptiPCSamplingDisable(&pcSamplingDisableParams));"""
_NODISABLE_BLOCK = """                    // Reentrancy deadlock escape: see pc_sampling_pass.py, patch (8).
                    if (getenv("PCS_DEFER_DISABLE") && atoi(getenv("PCS_DEFER_DISABLE")) != 0)
                    {
                        std::cout << "[pcs] deferring cuptiPCSamplingDisable for context "
                                  << pResourceData->context
                                  << " (PCS_DEFER_DISABLE)" << std::endl;
                    }
                    else
                    {
                        CUpti_PCSamplingDisableParams pcSamplingDisableParams = {};
                        pcSamplingDisableParams.size = CUpti_PCSamplingDisableParamsSize;
                        pcSamplingDisableParams.ctx = pResourceData->context;
                        CUPTI_API_CALL(cuptiPCSamplingDisable(&pcSamplingDisableParams));
                    }"""


# (5) Make CONTEXT_CREATED enable NON-FATAL (a single context failing must not abort the
# whole run -- the original CUPTI_ERROR_NOT_INITIALIZED crash) and log per-context enable
# results + per-context sample counts at destroy (K1: do the enabled contexts actually
# collect any samples, or do kernels run on un-enabled green/sub-contexts?).
_CTXCREATE_ANCHOR = (
    "                        CUpti_PCSamplingEnableParams pcSamplingEnableParams = {};\n"
    "                        pcSamplingEnableParams.size = CUpti_PCSamplingEnableParamsSize;\n"
    "                        pcSamplingEnableParams.ctx = pResourceData->context;\n"
    "                        CUPTI_API_CALL(cuptiPCSamplingEnable(&pcSamplingEnableParams));"
)
_CTXCREATE_BLOCK = (
    "                        // Non-fatal enable: a single context that cannot be enabled\n"
    "                        // (e.g. CUPTI_ERROR_NOT_INITIALIZED) must not abort the run.\n"
    "                        if (pcs_enable_ctx(pResourceData->context) != CUPTI_SUCCESS)\n"
    "                        {\n"
    "                            g_contextInfoMutex.lock();\n"
    "                            std::map<CUcontext, ContextInfo*>::iterator _it = g_contextInfoMap.find(pResourceData->context);\n"
    "                            if (_it != g_contextInfoMap.end()) { free(_it->second); g_contextInfoMap.erase(_it); }\n"
    "                            g_contextInfoMutex.unlock();\n"
    "                            break;\n"
    "                        }"
)
_MODLOAD_ANCHOR = (
    "                    if (contextStateMapItr == g_contextInfoMap.end())\n"
    "                    {\n"
    '                        std::cout << "Error : Context not found in map" << std::endl;\n'
    "                        exit(EXIT_FAILURE);\n"
    "                    }"
)
_MODLOAD_BLOCK = (
    "                    if (contextStateMapItr == g_contextInfoMap.end())\n"
    "                    {\n"
    "                        // Module loaded on a context we never enabled (skipped/late\n"
    "                        // context): skip rather than aborting the workload.\n"
    "                        g_contextInfoMutex.unlock();\n"
    "                        break;\n"
    "                    }"
)
_CTXDESTROY_ANCHOR = (
    "                    itr = g_contextInfoMap.find(pResourceData->context);\n"
    "                    if (itr == g_contextInfoMap.end())\n"
    "                    {\n"
    '                        std::cout << "Warning : This context not found in map of context which enabled PC sampling." << std::endl;\n'
    "                    }\n"
    "                    g_contextInfoMutex.unlock();"
)
_CTXDESTROY_BLOCK = (
    "                    itr = g_contextInfoMap.find(pResourceData->context);\n"
    "                    if (itr == g_contextInfoMap.end())\n"
    "                    {\n"
    "                        // Destroy of a context we never enabled: skip the drain rather\n"
    "                        // than dereferencing an end() iterator.\n"
    "                        g_contextInfoMutex.unlock();\n"
    "                        break;\n"
    "                    }\n"
    "                    g_contextInfoMutex.unlock();"
)


def _patch_mps_lazy_enable(cpp_path: Path) -> None:
    """Idempotently rewrite the shipped sample to enable PC sampling lazily on first
    launch (MPS-compatible) instead of from the CONTEXT_CREATED resource callback."""
    try:
        text = cpp_path.read_text()
    except OSError:
        return
    if _LAZY_MARKER in text:
        return
    if any(m in text for m in _STALE_MARKERS):
        print(f"[build] WARNING: {cpp_path} was patched by an older revision of "
              "pc_sampling_pass.py and is missing the current patches. Its anchors are "
              "already consumed, so it cannot be patched in place. Rebuild with "
              "--build --force to re-copy the pristine CUPTI sample.")
        return
    ok = True
    if _LAZY_HELPER_ANCHOR in text:
        text = text.replace(_LAZY_HELPER_ANCHOR, _LAZY_HELPER_BLOCK, 1)
    else:
        ok = False
    if _LAZY_LAUNCH_ANCHOR in text:
        text = text.replace(_LAZY_LAUNCH_ANCHOR, _LAZY_LAUNCH_BLOCK, 1)
    else:
        ok = False
    if _EX_CASE_ANCHOR in text:
        text = text.replace(_EX_CASE_ANCHOR, _EX_CASE_BLOCK, 1)
    else:
        ok = False
    if _EX_SUBSCRIBE_ANCHOR in text:
        text = text.replace(_EX_SUBSCRIBE_ANCHOR, _EX_SUBSCRIBE_BLOCK, 1)
    else:
        ok = False
    if _RT_SUBSCRIBE_ANCHOR in text:
        text = text.replace(_RT_SUBSCRIBE_ANCHOR, _RT_SUBSCRIBE_BLOCK, 1)
    else:
        ok = False
    if _RT_CASE_ANCHOR in text:
        text = text.replace(_RT_CASE_ANCHOR, _RT_CASE_BLOCK, 1)
    else:
        ok = False
    if _CTXCREATE_ANCHOR in text:
        text = text.replace(_CTXCREATE_ANCHOR, _CTXCREATE_BLOCK, 1)
    else:
        ok = False
    # Order matters: the helper must be inserted before the thread that calls it.
    if _ATTACH_HELPER_ANCHOR in text:
        text = text.replace(_ATTACH_HELPER_ANCHOR, _ATTACH_HELPER_BLOCK, 1)
    else:
        ok = False
    if _ATTACH_ANCHOR in text:
        text = text.replace(_ATTACH_ANCHOR, _ATTACH_BLOCK, 1)
    else:
        ok = False
    if _GREENGUARD_ANCHOR in text:
        text = text.replace(_GREENGUARD_ANCHOR, _GREENGUARD_BLOCK, 1)
    else:
        ok = False
    if _MODLOAD_ANCHOR in text:
        text = text.replace(_MODLOAD_ANCHOR, _MODLOAD_BLOCK, 1)
    else:
        ok = False
    if _CTXDESTROY_ANCHOR in text:
        text = text.replace(_CTXDESTROY_ANCHOR, _CTXDESTROY_BLOCK, 1)
    else:
        ok = False
    if _NODISABLE_ANCHOR in text:
        text = text.replace(_NODISABLE_ANCHOR, _NODISABLE_BLOCK, 1)
    else:
        ok = False
    if not ok:
        print(f"[build] WARNING: could not patch lazy in-app enable into {cpp_path} "
              "(anchor not found); PC sampling will not work under MPS.")
        return
    cpp_path.write_text(text)
    print(f"[build] patched lazy in-app PC-sampling enable (MPS-compatible) into {cpp_path}")


# --------------------------------------------------------------------------- #
# Build
# --------------------------------------------------------------------------- #
def build(force: bool = False) -> Dict[str, str]:
    """Build libpc_sampling_continuous.so + the decode utility into _BUILD_DIR.

    Returns {"inject_lib": ..., "decoder": ..., "wrapper": ...}.
    """
    cuda = _cuda_home()
    samples = _cupti_samples_dir(cuda)
    _BUILD_DIR.mkdir(parents=True, exist_ok=True)
    out: Dict[str, str] = {}

    # The shipped Makefiles assume an in-tree relative layout (../../include,
    # ../common, ../../lib64). We build a copy in the workspace, so feed make
    # ABSOLUTE overrides for every path it would otherwise resolve relatively.
    # Command-line assignments override the Makefile's ``:=`` defaults.
    inc = _cupti_include_dir(cuda)
    common = _cupti_common_dir(cuda)
    main_inc = _main_include_dir(cuda)
    lib_dirs = _cupti_lib_dirs(cuda)
    cupti_lib = lib_dirs[0] if lib_dirs else str(cuda / "lib64")
    stub = _cuda_stub_dir(cuda)
    includes = f'-I"{inc}" -I"{common}" -I"{main_inc}"'
    mk_overrides = [
        f"CUDA_INSTALL_PATH={cuda}",
        f"INCLUDES={includes}",
        f"EXTRAS_LIB_PATH={cupti_lib}",
        f"LIB_PATH={stub or cupti_lib}",
    ]

    for sub, artifact in (("pc_sampling_continuous",
                           "libpc_sampling_continuous.so"),
                          ("pc_sampling_utility", "pc_sampling_utility")):
        src = samples / sub
        if not src.is_dir():
            if sub == "pc_sampling_utility":
                # Some CUDA versions name the decoder differently; tolerate.
                continue
            raise SystemExit(f"missing CUPTI sample: {src}")
        dst = _BUILD_DIR / sub
        if force and dst.exists():
            shutil.rmtree(dst)
        if not dst.exists():
            shutil.copytree(src, dst)
        if sub == "pc_sampling_continuous":
            _patch_mps_lazy_enable(dst / "pc_sampling_continuous.cpp")
        built = dst / artifact
        if force or not built.exists():
            cmd = ["make", *mk_overrides]
            print(f"[build] {' '.join(cmd)}  (cwd={dst})")
            rc = subprocess.run(cmd, cwd=str(dst)).returncode
            if rc != 0:
                raise SystemExit(f"make failed in {dst} (rc={rc})")
        if built.exists():
            if artifact.endswith(".so"):
                out["inject_lib"] = str(built)
                wrapper = dst / "libpc_sampling_continuous.pl"
                if wrapper.exists():
                    out["wrapper"] = str(wrapper)
            else:
                out["decoder"] = str(built)
    if "inject_lib" not in out:
        raise SystemExit("did not produce libpc_sampling_continuous.so")
    print(f"[build] inject_lib : {out['inject_lib']}")
    if out.get("decoder"):
        print(f"[build] decoder    : {out['decoder']}")
    return out


def _resolve_built() -> Dict[str, str]:
    """Locate already-built artifacts, building on demand if absent."""
    lib = _BUILD_DIR / "pc_sampling_continuous" / "libpc_sampling_continuous.so"
    if not lib.exists():
        return build()
    out = {"inject_lib": str(lib)}
    wrap = _BUILD_DIR / "pc_sampling_continuous" / "libpc_sampling_continuous.pl"
    if wrap.exists():
        out["wrapper"] = str(wrap)
    dec = _BUILD_DIR / "pc_sampling_utility" / "pc_sampling_utility"
    if dec.exists():
        out["decoder"] = str(dec)
    return out


# --------------------------------------------------------------------------- #
# Run (inject) + decode
# --------------------------------------------------------------------------- #
def _ld_env(cuda: Path, inject_lib: Optional[str] = None) -> Dict[str, str]:
    """An env with LD_LIBRARY_PATH covering the injection .so + CUPTI libs.

    Used both to inject the sampler (with CUDA_INJECTION64_PATH) and to run the
    decode utility (which needs libpcsamplingutil/libcupti).
    """
    env = dict(os.environ)
    ld: List[str] = []
    if inject_lib:
        ld.append(os.path.dirname(inject_lib))
    ld += _cupti_lib_dirs(cuda)
    if env.get("LD_LIBRARY_PATH"):
        ld.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = ":".join(p for p in ld if p)
    return env


def _injection_param(file_name: str, sampling_period: Optional[int],
                     collection_mode: Optional[int], hw_buf_size: Optional[int],
                     circular_buf_count: Optional[int],
                     circular_buf_record_count: Optional[int],
                     scratch_buf_size: Optional[int],
                     extra: Optional[str]) -> str:
    """Build the sampler's INJECTION_PARAM string (same options the shipped perl
    wrapper assembles, set directly so we don't depend on perl)."""
    parts: List[str] = ["--file-name", file_name]
    if collection_mode:
        parts += ["--collection-mode", str(int(collection_mode))]
    if sampling_period:
        parts += ["--sampling-period", str(int(sampling_period))]
    if scratch_buf_size:
        parts += ["--scratch-buf-size", str(int(scratch_buf_size))]
    if hw_buf_size:
        parts += ["--hw-buf-size", str(int(hw_buf_size))]
    if circular_buf_record_count:
        parts += ["--pc-circular-buf-record-count",
                  str(int(circular_buf_record_count))]
    if circular_buf_count:
        parts += ["--circular-buf-count", str(int(circular_buf_count))]
    s = " ".join(parts)
    if extra:
        s += " " + extra
    return s


def run_workload(workload: str, out_dir: Path,
                 sampling_period: Optional[int] = None,
                 collection_mode: Optional[int] = None,
                 hw_buf_size: Optional[int] = None,
                 circular_buf_count: Optional[int] = 20,
                 circular_buf_record_count: Optional[int] = 1000,
                 scratch_buf_size: Optional[int] = None,
                 extra_args: Optional[str] = None) -> List[Path]:
    """Run ``workload`` (a shell command) under the injected sampler.

    The sampler is configured via the ``INJECTION_PARAM`` env var (exactly what
    the shipped perl wrapper sets), so this has no perl dependency. It writes one
    binary dump per CUDA context into ``out_dir`` (``<ctxid>_pcsampling.dat``).
    Returns the list of produced files.

    The buffer defaults (``circular_buf_count=20``,
    ``circular_buf_record_count=1000``) are bumped above the sampler's stock
    values because the stock buffers overflow ("hardware buffer is full") on
    realistic kernels; tune ``hw_buf_size`` / ``sampling_period`` per host.
    """
    cuda = _cuda_home()
    built = _resolve_built()
    out_dir.mkdir(parents=True, exist_ok=True)
    env = _ld_env(cuda, built["inject_lib"])
    env["CUDA_INJECTION64_PATH"] = built["inject_lib"]
    file_name = "pcsampling.dat"
    env["INJECTION_PARAM"] = _injection_param(
        file_name, sampling_period, collection_mode, hw_buf_size,
        circular_buf_count, circular_buf_record_count, scratch_buf_size,
        extra_args)
    # The sampler dumps <ctxid>_<file-name> in the app's CWD; run in out_dir.
    for f in out_dir.glob(f"*{file_name}"):
        f.unlink()
    print(f"[run] INJECTION_PARAM={env['INJECTION_PARAM']!r}")
    print(f"[run] CUDA_INJECTION64_PATH={env['CUDA_INJECTION64_PATH']}")
    print(f"[run] $ {workload}   (cwd={out_dir})")
    proc = subprocess.run(workload, shell=True, cwd=str(out_dir),
                          env=env, executable="/bin/bash",
                          capture_output=True, text=True)
    rc = proc.returncode
    # Echo the workload's own output so the live console still shows progress.
    if proc.stdout:
        sys.stdout.write(proc.stdout)
    if proc.stderr:
        sys.stderr.write(proc.stderr)
    if rc != 0:
        print(f"[run] WARNING: workload returned rc={rc}", file=sys.stderr)
    dumps = sorted(out_dir.glob(f"*{file_name}"))
    if not dumps:
        _explain_no_dumps(proc, rc)
    return dumps


# The injection lib is patched (see _patch_mps_lazy_enable) to enable PC sampling lazily
# on the first kernel-launch callback for an unknown context, using the context handle
# carried by the DRIVER_API/RUNTIME_API launch callback, instead of relying on the
# CUPTI_CBID_RESOURCE_CONTEXT_CREATED callback (which never fires in an MPS client).
# NOTE: on the cuPHY testbench this collects ZERO samples (the pass is default-off) --
# cuPHY's kernels launch via CUDA's internal/device-graph path, which never surfaces a
# launch callback to the Callback API, so the lazy enable never fires; and the only
# context that does fire CONTEXT_CREATED is not where the kernels run (green sub-contexts
# under green contexts, or the MPS server under MPS). See the long comment above
# _patch_mps_lazy_enable. For such workloads "no dumps" is expected; the live memory-wait
# signal comes from nsys gpu-metrics (contention index + execution-regime decomposition).
_PCS_ENABLE_FAIL_RE = re.compile(
    r"cuptiPCSampling(Enable|Disable).*"
    r"(CUPTI_ERROR_NOT_INITIALIZED|CUPTI_ERROR_INVALID_OPERATION|CUPTI_ERROR_NOT_SUPPORTED)")


def _explain_no_dumps(proc: "subprocess.CompletedProcess", rc: int) -> None:
    """Print an accurate, actionable reason why no PC-sampling dump was produced.

    PC sampling works under MPS now (lazy in-app enable on first launch), so the
    remaining causes are real failures: the enable API was rejected, the sampler
    never injected, the workload launched no kernels, or the HW buffer overflowed."""
    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    injected = "Initialize injection" in out
    if injected and _PCS_ENABLE_FAIL_RE.search(out):
        print(
            "[run] WARNING: no PC-sampling dumps. A cuptiPCSampling* API was rejected "
            "on a context created by this workload.\n"
            "[run]          The lazy in-app enable (MPS-compatible) is applied when "
            "the injection lib was built with the current patch -- rebuild it with "
            "'python3 -m gpu_perf_profile.capture.pc_sampling_pass --build --force' and retry. If it still "
            "fails with CUPTI_ERROR_NOT_SUPPORTED, the device/platform does not "
            "support PC sampling (e.g. MIG/vGPU/confidential compute).\n"
            "[run]          As a fallback use the NCU (isolated) stall_breakdown "
            "(see docs/methodology_measurement.md sec 3.2).", file=sys.stderr)
    elif "hardware buffer is full" in out:
        print("[run] WARNING: no PC-sampling dumps -- the HW buffer overflowed "
              "('hardware buffer is full'). Raise --sampling-period (sparser) "
              "and/or --circular-buf-count / --hw-buf-size.", file=sys.stderr)
    elif not injected:
        print("[run] WARNING: no PC-sampling dumps -- the sampler never "
              "initialized ('Initialize injection' not seen). Check that "
              "CUDA_INJECTION64_PATH and LD_LIBRARY_PATH reach the workload "
              "process (sudo/env sanitization can strip them).", file=sys.stderr)
    else:
        print(f"[run] WARNING: no PC-sampling dumps produced (workload rc={rc}; "
              "sampler attached but produced no records).", file=sys.stderr)


# A single decoded PC record line carries many
# "smsp__pcsamp_warps_issue_stalled_<reason>: <count>" pairs (comma-separated).
# Each <reason> also has a "<reason>_not_issued" companion which is a SUBSET of
# the base count (it double-counts), so we match base reasons and drop the
# _not_issued / _issued companions.
_PAIR_RE = re.compile(
    r"smsp__pcsamp_warps_issue_stalled_([A-Za-z0-9_]+?)\s*:\s*(\d+)")


def _canon_reason(raw: str) -> Optional[str]:
    """Map a CUPTI stall-reason token (already stripped of the
    ``smsp__pcsamp_warps_issue_stalled_`` prefix by ``_PAIR_RE``) to a canonical
    analyzer key. Returns None for the companion ``*_not_issued`` / ``*_issued``
    tokens (subset counts that would double-count) and unknown reasons."""
    s = raw.strip().lower().replace("-", "_").replace(" ", "_")
    if s.endswith("_not_issued") or s.endswith("_issued"):
        return None
    s = re.sub(r"^(smsp__pcsamp_warps_issue_)?stalled_", "", s)
    s = re.sub(r"_per_issue_active.*$", "", s)
    if s in _REASON_ALIASES:
        return _REASON_ALIASES[s]
    if s in _CANON_REASONS:
        return s
    for key in _CANON_REASONS:
        if key in s:
            return key
    return None


def decode_to_csv(dumps: List[Path], decoder: Optional[str], out_csv: Path,
                  cuda: Optional[Path] = None) -> Dict[str, int]:
    """Decode the binary dumps into aggregated {reason: samples} and write CSV.

    The CUPTI ``pc_sampling_utility`` prints one line per sampled PC, each line
    listing every stall reason as
    ``smsp__pcsamp_warps_issue_stalled_<reason>: <count>`` pairs. We sum the
    base reasons (dropping the ``*_not_issued`` subset companions) per canonical
    key. The decoder is run with ``--file-name <dump>`` and needs CUPTI libs on
    LD_LIBRARY_PATH.
    """
    totals: Dict[str, int] = {r: 0 for r in _CANON_REASONS}
    env = _ld_env(cuda or _cuda_home())
    if decoder:
        for d in dumps:
            try:
                res = subprocess.run([decoder, "--file-name", str(d)],
                                     capture_output=True, text=True, env=env)
                text = res.stdout
                if res.returncode != 0 and not text:
                    print(f"[decode] {d}: rc={res.returncode} "
                          f"{res.stderr[:200]}", file=sys.stderr)
            except Exception as e:                      # noqa: BLE001
                print(f"[decode] {d}: {e}", file=sys.stderr)
                continue
            for name, count in _PAIR_RE.findall(text):
                reason = _canon_reason(name)
                if reason:
                    totals[reason] += int(count)
    else:
        print("[decode] no decode utility built; writing empty histogram. "
              "Build pc_sampling_utility or decode the dumps manually into "
              f"{out_csv} (schema: reason,samples).", file=sys.stderr)

    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["reason", "samples"])
        for r in _CANON_REASONS:
            w.writerow([r, totals[r]])
    nz = sum(v for v in totals.values())
    stall = sum(v for r, v in totals.items()
                if r not in ("selected", "not_selected"))
    mem = sum(totals[r] for r in
              ("long_scoreboard", "mio_throttle", "lg_throttle", "tex_throttle"))
    print(f"[decode] wrote {out_csv} (total={nz} samples; stall={stall}; "
          f"memory-side={mem} = {100.0 * mem / stall if stall else 0:.1f}% of "
          "stalls)")
    return totals


def run(workload: str, out_dir: Path,
        sampling_period: Optional[int] = None,
        collection_mode: Optional[int] = None,
        hw_buf_size: Optional[int] = None,
        circular_buf_count: Optional[int] = 20,
        circular_buf_record_count: Optional[int] = 1000,
        scratch_buf_size: Optional[int] = None,
        extra_args: Optional[str] = None) -> Path:
    built = _resolve_built()
    dumps = run_workload(
        workload, out_dir, sampling_period=sampling_period,
        collection_mode=collection_mode, hw_buf_size=hw_buf_size,
        circular_buf_count=circular_buf_count,
        circular_buf_record_count=circular_buf_record_count,
        scratch_buf_size=scratch_buf_size, extra_args=extra_args)
    out_csv = out_dir / _STALL_CSV
    decode_to_csv(dumps, built.get("decoder"), out_csv, _cuda_home())
    return out_csv


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", action="store_true",
                    help="build the CUPTI sampler + decoder and exit")
    ap.add_argument("--force", action="store_true",
                    help="force a clean rebuild with --build")
    sub = ap.add_subparsers(dest="cmd")
    rp = sub.add_parser("run", help="run a workload under the injected sampler")
    rp.add_argument("--workload", required=True,
                    help="shell command for the live workload (same as pass1)")
    rp.add_argument("--out-dir", required=True,
                    help="cell dir; pcsampling_stalls.csv is written here")
    rp.add_argument("--sampling-period", type=int, default=None,
                    help="CUPTI sampling period exponent (5..31; higher=sparser)")
    rp.add_argument("--collection-mode", type=int, default=None,
                    help="1=continuous (default), 2=kernel-serialized")
    rp.add_argument("--hw-buf-size", type=int, default=None,
                    help="HW buffer size in bytes (raise on overflow)")
    rp.add_argument("--circular-buf-count", type=int, default=20,
                    help="number of circular buffers (default 20)")
    rp.add_argument("--circular-buf-record-count", type=int, default=1000,
                    help="PC records per circular buffer (default 1000)")
    rp.add_argument("--scratch-buf-size", type=int, default=None,
                    help="scratch buffer size in bytes")
    rp.add_argument("--extra-args", default=None,
                    help="extra options appended to INJECTION_PARAM verbatim")
    args = ap.parse_args(argv)

    if args.build:
        build(force=args.force)
        return 0
    if args.cmd == "run":
        run(args.workload, Path(args.out_dir).resolve(),
            sampling_period=args.sampling_period,
            collection_mode=args.collection_mode,
            hw_buf_size=args.hw_buf_size,
            circular_buf_count=args.circular_buf_count,
            circular_buf_record_count=args.circular_buf_record_count,
            scratch_buf_size=args.scratch_buf_size,
            extra_args=args.extra_args)
        return 0
    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
