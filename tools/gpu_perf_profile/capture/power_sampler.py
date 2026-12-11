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

"""Sample GPU board power + clocks concurrently with a workload capture.

This is the data layer for the **power** half of the headroom study: while the
nsys/ncu passes run (or any workload runs), this records a time series of board
power, SM/memory clock, utilization, and temperature so the analyzer can form
power-budget headroom and fit a load-factor power model.

It prefers NVML (``pynvml``) when available (lowest overhead, true poll), and
otherwise streams ``nvidia-smi --query-gpu ... -lms`` -- so it has **no hard
dependency** beyond a working ``nvidia-smi``. Output is a tidy CSV:

    t_s,power_w,sm_clock_mhz,mem_clock_mhz,gpu_util_pct,mem_util_pct,temp_c

Usage (run it alongside a capture; stop it with SIGINT/SIGTERM, or bound it):

    # background it around a capture cell:
    python3 -m gpu_perf_profile.capture.power_sampler --out power.csv --interval-ms 50 &
    SMP=$!
    ... run the nsys pass / workload ...
    kill -INT $SMP

    # or bound the duration:
    python3 -m gpu_perf_profile.capture.power_sampler --out power.csv --interval-ms 50 --duration-s 30

The same module provides ``load_csv`` / ``summarize`` used by
``utilization_analyzer.py`` (and they are GPU-free, so the analysis side is
testable without hardware).
"""
from __future__ import annotations
if not __package__:
    raise SystemExit('run this as a module, from the tool directory: '
                     'PYTHONPATH=.. python3 -m gpu_perf_profile.capture.power_sampler')
import argparse
import csv
import os
import signal
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Optional, Sequence
CSV_FIELDS = ['t_s', 'power_w', 'sm_clock_mhz', 'mem_clock_mhz', 'gpu_util_pct', 'mem_util_pct', 'temp_c']
_SMI_QUERY = 'power.draw,clocks.sm,clocks.mem,utilization.gpu,utilization.memory,temperature.gpu'
def _try_nvml():
    try:
        import pynvml
    except Exception:
        return None
    try:
        pynvml.nvmlInit()
        return pynvml
    except Exception:
        return None
def _nvml_sample(pynvml, handle) -> List[Optional[float]]:
    def _g(fn, *a, scale=1.0):
        try:
            return float(fn(*a)) * scale
        except Exception:
            return None
    power = _g(pynvml.nvmlDeviceGetPowerUsage, handle, scale=0.001)
    sm = _g(pynvml.nvmlDeviceGetClockInfo, handle, pynvml.NVML_CLOCK_SM)
    mem = _g(pynvml.nvmlDeviceGetClockInfo, handle, pynvml.NVML_CLOCK_MEM)
    util_g = util_m = None
    try:
        u = pynvml.nvmlDeviceGetUtilizationRates(handle)
        util_g, util_m = (float(u.gpu), float(u.memory))
    except Exception:
        pass
    temp = _g(pynvml.nvmlDeviceGetTemperature, handle, pynvml.NVML_TEMPERATURE_GPU)
    return [power, sm, mem, util_g, util_m, temp]
def _smi_stream(gpu_index: int, interval_ms: int):
    """Yield one sample list per interval from a persistent nvidia-smi process."""
    cmd = ['nvidia-smi', f'--id={gpu_index}', f'--query-gpu={_SMI_QUERY}', '--format=csv,noheader,nounits', f'-lms={interval_ms}']
    # A file rather than a pipe: nothing reads stderr until the process ends,
    # and a full pipe would stall it mid-run.
    errf = tempfile.TemporaryFile(mode='w+')
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errf,
                            text=True, bufsize=1)
    emitted = False
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(',')]
            vals = []
            for p in parts:
                try:
                    vals.append(float(p))
                except ValueError:
                    vals.append(None)
            vals = (vals + [None] * 6)[:6]
            if all((v is None for v in vals)):
                continue
            emitted = True
            yield vals
        # stdout closed on its own: nvidia-smi exited rather than being stopped.
        rc = proc.wait()
        if rc != 0 or not emitted:
            errf.seek(0)
            err = errf.read().strip()
            when = 'during sampling' if emitted else 'without one usable sample'
            raise RuntimeError(f'nvidia-smi exited (rc={rc}) {when}'
                               + (f': {err[-300:]}' if err else ''))
    finally:
        try:
            proc.terminate()
            proc.wait(timeout=2)
        except Exception:
            proc.kill()
        errf.close()
def run(out_path: str, interval_ms: int=50, gpu_index: int=0, duration_s: Optional[float]=None) -> int:
    """Record samples to ``out_path`` until duration elapses or a signal lands."""
    stop = {'flag': False}
    def _handler(_signum, _frame):
        stop['flag'] = True
    signal.signal(signal.SIGINT, _handler)
    signal.signal(signal.SIGTERM, _handler)
    t0 = time.monotonic()
    n = 0
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or '.', exist_ok=True)
    with open(out_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(CSV_FIELDS)
        f.flush()
        pynvml = _try_nvml()
        if pynvml is not None:
            handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
            src = 'nvml'
            while not stop['flag']:
                t = time.monotonic() - t0
                w.writerow([round(t, 4)] + _nvml_sample(pynvml, handle))
                n += 1
                if n % 20 == 0:
                    f.flush()
                if duration_s is not None and t >= duration_s:
                    break
                time.sleep(max(0.0, interval_ms / 1000.0))
        else:
            src = 'nvidia-smi'
            for vals in _smi_stream(gpu_index, interval_ms):
                if stop['flag']:
                    break
                t = time.monotonic() - t0
                w.writerow([round(t, 4)] + vals)
                n += 1
                if n % 20 == 0:
                    f.flush()
                if duration_s is not None and t >= duration_s:
                        break
    sys.stderr.write(f'[power_sampler] wrote {n} samples via {src} -> {out_path}\n')
    return 0 if n else 1
def load_csv(path: str) -> Dict[str, List[float]]:
    """Load a power CSV into column arrays (missing cells become NaN)."""
    cols = {k: [] for k in CSV_FIELDS}
    with open(path, newline='') as f:
        r = csv.DictReader(f)
        for row in r:
            for k in CSV_FIELDS:
                v = row.get(k)
                try:
                    cols[k].append(float(v))
                except (TypeError, ValueError):
                    cols[k].append(float('nan'))
    return cols
def _finite(xs: Sequence[float]) -> List[float]:
    return [x for x in xs if x == x]
def _pct(xs: Sequence[float], frac: float) -> Optional[float]:
    vals = sorted(_finite(xs))
    if not vals:
        return
    idx = min(int(frac * len(vals)), len(vals) - 1)
    return vals[idx]
def _mean(xs: Sequence[float]) -> Optional[float]:
    vals = _finite(xs)
    return sum(vals) / len(vals) if vals else None
def summarize(cols: Dict[str, List[float]], tail_frac: float=0.99) -> Dict[str, Optional[float]]:
    """Reduce power-CSV columns to the stats the analyzer needs.

    ``tail_frac`` is the percentile used for the power tail (e.g. 0.999 for
    P99.9); the same tail discipline the latency headroom uses.
    """
    pw = cols.get('power_w', [])
    smc = cols.get('sm_clock_mhz', [])
    tc = cols.get('temp_c', [])
    smc_f = _finite(smc)
    out = {'n_samples': len(_finite(pw)), 'power_mean_w': _mean(pw), 'power_p99_w': _pct(pw, tail_frac), 'power_max_w': max(_finite(pw)) if _finite(pw) else None, 'sm_clock_mhz_mean': _mean(smc), 'mem_clock_mhz_mean': _mean(cols.get('mem_clock_mhz', [])), 'gpu_util_pct_mean': _mean(cols.get('gpu_util_pct', [])), 'temp_c_mean': _mean(tc)}
    # Clock spread and the temperature peak. A mean clock alone cannot show a
    # capping excursion: a run that spent a tenth of its time 300 MHz low has
    # nearly the same mean as one that held its clock throughout.
    out.update({
        'sm_clock_mhz_min': min(smc_f) if smc_f else None,
        'sm_clock_mhz_max': max(smc_f) if smc_f else None,
        'sm_clock_mhz_p01': _pct(smc, 0.01) if smc_f else None,
        'sm_clock_n_samples': len(smc_f),
        'temp_c_max': max(_finite(tc)) if _finite(tc) else None,
    })
    return out
def main(argv: Optional[List[str]]=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True, help='output CSV path')
    ap.add_argument('--interval-ms', type=int, default=50)
    ap.add_argument('--gpu-index', type=int, default=0)
    ap.add_argument('--duration-s', type=float, default=None, help='stop after N seconds (default: until SIGINT/SIGTERM)')
    args = ap.parse_args(argv)
    return run(args.out, interval_ms=args.interval_ms, gpu_index=args.gpu_index, duration_s=args.duration_s)
if __name__ == '__main__':
    raise SystemExit(main())