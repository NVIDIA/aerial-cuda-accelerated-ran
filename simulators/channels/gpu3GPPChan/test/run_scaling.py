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

"""Run the documented SLS GPU scaling matrix and retain its measurement evidence.

Run inside the Aerial container with the component Python environment.
Requires PyYAML, nvidia-smi and a built Release 19 sls_chan_ex.
"""

import argparse
import copy
import csv
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import time
from pathlib import Path
from datetime import datetime
from typing import TextIO

import yaml


def gpu_query(gpu: str, fields: str) -> str:
    return subprocess.check_output(
        ['nvidia-smi', '--id=' + gpu, '--query-gpu=' + fields,
         '--format=csv,noheader,nounits'], text=True, timeout=15).strip()


def sampled_memory_peak(samples: str, started: float, finished: float | None) -> float | None:
    """Return the largest valid sample within the workload's wall-clock interval."""
    if finished is None:
        return None
    eligible = []
    for line in samples.splitlines():
        try:
            timestamp, value = line.rsplit(',', 1)
            observed = datetime.strptime(timestamp.strip(), '%Y/%m/%d %H:%M:%S.%f').timestamp()
            memory = float(value)
        except (ValueError, OverflowError):
            continue
        if started <= observed <= finished and math.isfinite(memory) and memory >= 0:
            eligible.append(memory)
    return max(eligible) if eligible else None


def run_workload(command: list[str], *, cwd: Path, env: dict[str, str],
                 log: TextIO, timeout: int) -> tuple[int, float, float | None]:
    """Return exit status and a conservative window inside the child lifetime.

    Popen returns after exec succeeds. The end is the last poll that confirmed
    the child was alive, rather than the time wait returned after child exit.
    This may omit the final 50 ms, but cannot count launch/return idle samples.
    """
    with subprocess.Popen(command, cwd=cwd, env=env, stdout=log,
                          stderr=subprocess.STDOUT) as workload:
        started = time.time()
        deadline = time.monotonic() + timeout
        last_alive = None
        try:
            while True:
                checked = time.time()
                code = workload.poll()
                if code is not None:
                    return code, started, last_alive
                last_alive = checked
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    workload.kill()
                    workload.wait()
                    return 124, started, last_alive
                try:
                    code = workload.wait(timeout=min(0.05, remaining))
                    return code, started, last_alive
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if workload.poll() is None:
                workload.kill()
                workload.wait()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--gpu', default='0', help='nvidia-smi GPU index or UUID')
    parser.add_argument('--timeout', type=int, default=900, help='Seconds per process')
    parser.add_argument('--bs-antennas', type=int, nargs='+', default=[4, 16, 64, 128],
                        help='Physical BS element counts (positive even integers)')
    args = parser.parse_args()
    if any(n <= 0 or n % 2 for n in args.bs_antennas) or len(set(args.bs_antennas)) != len(args.bs_antennas):
        parser.error('BS element counts must be distinct positive even integers')
    if args.timeout <= 0:
        parser.error('timeout must be positive')
    binary = args.binary.resolve(strict=True)
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error('output directory must be new or empty')
    output.mkdir(parents=True, exist_ok=True)
    component = Path(__file__).resolve().parents[1]
    matrix = yaml.safe_load((component / 'config/scaling_matrix.yaml').read_text())
    ue_counts, repeat_ids = matrix['ue_counts'], matrix['repeat_ids']
    base = yaml.safe_load((component / 'config/statistic_channel_config.yaml').read_text())
    gpu_uuid = gpu_query(args.gpu, 'uuid')
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu_uuid)
    hardware = gpu_query(args.gpu, 'name,driver_version,memory.total')
    metadata = {'hardware': hardware, 'binary_sha256': hashlib.sha256(binary.read_bytes()).hexdigest(),
                'bs_antennas': args.bs_antennas, 'sample_interval_ms': 100, 'repeats': len(repeat_ids), 'measured_ttis': 10,
                'warmup_calls': 1, 'timeout_seconds': args.timeout}
    if binary.parent.name == 'sls_chan' and binary.parent.parent.name == 'examples':
        library = binary.parent.parent.parent / 'src/libgpu3gppchan.so'
        if library.is_file():
            metadata['library_sha256'] = hashlib.sha256(library.read_bytes()).hexdigest()
    measurements = []
    for antennas in args.bs_antennas:
        for ues in ue_counts:
            case = output / f'bs{antennas}-ue{ues}'
            case.mkdir()
            config = copy.deepcopy(base)
            config['system_level'].update(n_ut=ues, n_site=1, n_sector_per_site=3,
                                          spatial_consistency_level=2)
            config['simulation'].update(cpu_only_mode=0, run_mode=0, internal_memory_mode=1)
            config['antenna_panels']['panel_0'].update(
                n_ant=antennas, ant_size=[1, 1, antennas // 2, 1, 2], antenna_virtual_enable=False)
            config['test_bench'].update(n_tti=10, rand_seed=0, continuous_fading=1,
                                        enable_half_precision=False)
            config_path = case / 'config.yaml'
            config_path.write_text(yaml.safe_dump(config, sort_keys=False))
            for repeat in repeat_ids:
                active = subprocess.check_output(
                    ['nvidia-smi', '--id=' + args.gpu, '--query-compute-apps=pid',
                     '--format=csv,noheader,nounits'], text=True, timeout=15).strip()
                if active:
                    raise RuntimeError('GPU is occupied; resume in a new result directory after reviewing the raw evidence')
                baseline = float(gpu_query(args.gpu, 'memory.used'))
                log_path = case / f'repeat-{repeat}.log'
                row = {'ues': ues, 'links': ues * 3, 'bs_antennas': antennas,
                       'ue_antennas': 4, 'repeat': repeat, 'baseline_mib': baseline}
                with (case / f'memory-{repeat}.csv').open('w') as samples, log_path.open('w') as log:
                    monitor = subprocess.Popen(
                        ['nvidia-smi', '--id=' + args.gpu, '--query-gpu=timestamp,memory.used',
                         '--format=csv,noheader,nounits', '--loop-ms=100'],
                        stdout=samples, stderr=subprocess.DEVNULL)
                    started = time.monotonic()
                    try:
                        row['exit_code'], workload_started, workload_finished = run_workload(
                            [str(binary), str(config_path)], cwd=case,
                            env=environment, log=log, timeout=args.timeout)
                    finally:
                        row['wall_seconds'] = round(time.monotonic() - started, 3)
                        monitor.terminate()
                        try:
                            monitor.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            monitor.kill()
                            monitor.wait()
                log = log_path.read_text()
                completed = re.findall(r'TTI (\d+): channel model run completed', log)
                row['completed_ttis'] = len(completed)
                row['status'] = 'PASS' if row['exit_code'] == 0 and completed == list(map(str, range(10))) else 'FAIL'
                row['sampled_peak_mib'] = sampled_memory_peak(
                    (case / f'memory-{repeat}.csv').read_text(),
                    workload_started, workload_finished)
                for field, label in [('cuda_ms', 'Average CUDA event time'),
                                     ('host_ms', 'Average CPU clock time'),
                                     ('initialization_snapshot_mib', 'GPU memory usage')]:
                    match = re.search(re.escape(label) + r': ([0-9.]+)', log)
                    row[field] = float(match[1]) if match else None
                    if match is None:
                        row['status'] = 'FAIL'
                if row['sampled_peak_mib'] is None or monitor.returncode not in (0, -15):
                    row['status'] = 'FAIL'
                measurements.append(row)
                (output / 'measurements.json').write_text(json.dumps(
                    {'metadata': metadata, 'measurements': measurements}, indent=2) + '\n')
                print(json.dumps(row), flush=True)
    summary = []
    for antennas in args.bs_antennas:
        for ues in ue_counts:
            rows = [r for r in measurements if r['ues'] == ues and r['bs_antennas'] == antennas]
            good = [r for r in rows if r['status'] == 'PASS']
            row = {'ues': ues, 'links': ues * 3, 'bs_antennas': antennas,
                   'successful_repeats': len(good), 'status': 'PASS' if len(good) == len(repeat_ids) else 'FAIL'}
            for field in ('cuda_ms', 'host_ms', 'initialization_snapshot_mib', 'sampled_peak_mib'):
                for stat, func in [('median', statistics.median), ('min', min), ('max', max)]:
                    row[field + '_' + stat] = func(r[field] for r in good) if good else None
            summary.append(row)
    with (output / 'summary.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    if any(r['status'] != 'PASS' for r in measurements):
        raise SystemExit('One or more runs failed; inspect retained logs and measurements.json')


if __name__ == '__main__':
    main()
