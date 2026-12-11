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

"""Exercise CI orchestration with synthetic delegates; no GPU or packages required."""

import json
import os
import signal
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

source = Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory(prefix='gpu3gppchan-entrypoint-') as tmp:
    sdk = Path(tmp) / 'checkout with spaces'
    component = sdk / 'simulators/channels/gpu3GPPChan'
    (component / 'test').mkdir(parents=True)
    (component / 'tooling').mkdir()
    (component / 'util').mkdir()
    shutil.copy(source / 'test/run_cicd_all.sh', component / 'test/run_cicd_all.sh')
    # Mock discovery and the analysis dependency probe, but use real Python for
    # the entrypoint's inventory/report validation. All fixtures stay temporary.
    (component / 'tooling/detect_environment.sh').write_text("""
gpu3gppchan_detect_runtime() { :; }
gpu3gppchan_prepare_cuda_environment() { :; }
gpu3gppchan_detect_python() { GPU3GPPCHAN_PYTHON_BIN="$1"; }
""")
    python = Path(tmp) / 'analysis-python'
    python.write_text(f"#!{sys.executable}\n" + """
import os, sys
if sys.argv[1:] == ['-c', 'import matplotlib,scipy,h5py,numpy,yaml']:
    sys.exit(int(os.environ.get('DEPENDENCY_FAIL', '0')))
os.execv(sys.executable, [sys.executable, *sys.argv[1:]])
""")
    python.chmod(0o755)
    log = Path(tmp) / 'calls.jsonl'
    delegate = f'#!{sys.executable}\n' + '''
from pathlib import Path
import json, os, sys
name = os.environ.get("CHECK_DELEGATE_NAME", Path(__file__).name)
with open(os.environ['CHECK_LOG'], 'a') as log:
    log.write(json.dumps({'name': name, 'args': sys.argv[1:], 'python': os.environ.get('PYTHON_BIN'), 'parallel': os.environ.get('CMAKE_BUILD_PARALLEL_LEVEL'), 'ccache': os.environ.get('CCACHE_DISABLE'), 'build': os.environ.get('GPU3GPPCHAN_STANDALONE_BUILD_DIR')}) + '\\n')
if name == 'build.sh':
    sys.exit(int(os.environ.get('BUILD_FAIL', '0')))
if '--list-cases' in sys.argv or '--list-legs' in sys.argv:
    print('synthetic-case')
sys.exit(5 if os.environ.get('FAIL_LEG') == name else 0)
'''
    names = ['run_cicd_calibration.sh', 'run_param_sweep.sh', 'run_python_tests.sh', 'run_tdl_cdl.sh']
    for name in names + ['build.sh', 'run_scaling.py']:
        path = component / ('tooling' if name == 'build.sh' else 'test') / name
        if name == 'build.sh':
            (component / 'test/mock_build.py').write_text(delegate)
            path.write_text('#!/bin/bash\nCHECK_DELEGATE_NAME=build.sh exec "$CHECK_PYTHON" "$(dirname "$0")/../test/mock_build.py" "$@"\n')
        else:
            path.write_text(delegate)
        path.chmod(0o755)
    (component / 'util/generate_report.py').write_text(delegate.split("if name == 'build.sh':")[0] + """
if os.environ.get('REPORT_WORKER_PIDS'):
    import signal, subprocess, time
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    child = subprocess.Popen([sys.executable, '-c',
        'import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(120)'])
    Path(os.environ['REPORT_WORKER_PIDS']).write_text(f'{os.getpid()} {child.pid}')
    while True:
        time.sleep(1)
results = Path(sys.argv[sys.argv.index('--results') + 1])
assert 'SUITE_RESULT\\t' in (results / 'run_cicd_all.log').read_text()
assert not (results / 'report-generation.log').read_text()
sys.exit(int(os.environ.get('REPORT_FAIL', '0')))
""")
    bindir = Path(tmp) / 'bin'
    bindir.mkdir()
    ctest = bindir / 'ctest'
    # Reuse only the call logger; CTest needs inventory and report modes.
    ctest_logger = delegate.split("if name == 'build.sh':")[0].replace(
        'name = os.environ.get("CHECK_DELEGATE_NAME", Path(__file__).name)',
        'name = "ctest_inventory" if "--show-only=json-v1" in sys.argv else "ctest"')
    ctest.write_text(ctest_logger + """
import xml.etree.ElementTree as ET
test_names = ['gpu3gppchan_wraparound_mobility',
              'gpu3gppchan_wraparound_mobility_gpu', 'gpu3gppchan_sls_abi',
              'gpu3gppchan_clause75', 'gpu3gppchan_clause75_gpu',
              'gpu3gppchan_ofdm_cp', 'gpu3gppchan_error_handling',
              'gpu3gppchan_isac_selection', 'gpu3gppchan_batch_timing',
              'gpu3gppchan_cicd_entrypoint']
if '--show-only=json-v1' in sys.argv:
    missing = os.environ.get('CTEST_MISSING')
    if missing:
        test_names.remove(test_names[-1] if missing == '1' else missing)
    tests = [{'name': n, 'command': ['/bin/true']} for n in test_names]
    if os.environ.get('CTEST_UNBUILT') == '1':
        tests[0].pop('command')
    if os.environ.get('CTEST_NOT_EXECUTABLE') == '1':
        tests[0]['command'] = ['/nonexistent/synthetic-test']
    if os.environ.get('CTEST_DISABLED') == '1':
        tests[0]['properties'] = [{'name': 'DISABLED', 'value': True}]
    print(json.dumps({'tests': tests}))
    sys.exit(0)
if os.environ.get('FAIL_LEG') == 'ctest':
    sys.exit(5)
if os.environ.get('CTEST_NO_REPORT') != '1':
    root = ET.Element('testsuite')
    missing = os.environ.get('CTEST_REPORT_MISSING')
    if missing:
        test_names.remove(test_names[-1] if missing == '1' else missing)
    for name in test_names:
        case = ET.SubElement(root, 'testcase', name=name, status='run')
        skip = os.environ.get('CTEST_SKIP')
        if (skip == '1' and name.endswith('_gpu')) or skip == name:
            ET.SubElement(case, 'skipped')
    ET.ElementTree(root).write(sys.argv[sys.argv.index('--output-junit') + 1])
""")
    ctest.chmod(0o755)
    env = dict(os.environ, PATH=str(bindir) + ':' + os.environ['PATH'], CHECK_LOG=str(log), PYTHON_BIN=str(python), CHECK_PYTHON=sys.executable)
    for key in ['CMAKE_BUILD_PARALLEL_LEVEL', 'GPU3GPPCHAN_STANDALONE_BUILD_DIR',
                'BUILD_FAIL', 'REPORT_FAIL', 'REPORT_WORKER_PIDS', 'FAIL_LEG', 'DEPENDENCY_FAIL', 'SLS_CHAN_EX', 'WORKER_PIDS',
                'CTEST_SKIP', 'CTEST_REPORT_MISSING',
                'CTEST_NO_REPORT', 'CTEST_MISSING', 'CTEST_UNBUILT',
                'CTEST_DISABLED', 'CTEST_NOT_EXECUTABLE', 'PYTHONOPTIMIZE']:
        env.pop(key, None)
    def run(
        args: Sequence[str] = (),
        extra: Mapping[str, str] | None = None,
    ) -> tuple[subprocess.CompletedProcess[str], list[dict[str, Any]]]:
        log.unlink(missing_ok=True)
        # Each invocation represents a separate CI run with fresh evidence.
        shutil.rmtree(sdk / 'gpu3gppchan_cicd_results', ignore_errors=True)
        result = subprocess.run(['bash', str(component / 'test/run_cicd_all.sh'), *args], cwd=sdk, env=dict(env, **(extra or {})), text=True, capture_output=True, timeout=20)
        calls = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        return result, calls
    result, calls = run()
    assert result.returncode == 0, result.stderr
    assert [c['name'] for c in calls] == ['build.sh', 'ctest_inventory', *names, 'ctest', 'run_scaling.py', 'generate_report.py']
    assert calls[0]['args'] == ['--cuda-archs', 'native', '--jobs', '8', '--tests']
    assert calls[0]['ccache'] == '1' and calls[0]['parallel'] == '8'
    default_build = str(component / ('build.ci.' + os.uname().machine))
    for call in [calls[2], calls[3], calls[5]]:
        assert call['args'][call['args'].index('--build-dir') + 1] == default_build
    assert calls[4]['python'] is None
    assert calls[4]['args'] == []
    scaling_call = next(c for c in calls if c['name'] == 'run_scaling.py')
    assert scaling_call['args'][scaling_call['args'].index('--binary') + 1] == str(Path(default_build) / 'examples/sls_chan/sls_chan_ex')
    assert scaling_call['args'][scaling_call['args'].index('--output-dir') + 1].endswith('/scaling')
    assert scaling_call['python'] == str(python)
    assert calls[-2]['name'] == 'run_scaling.py'
    print('PASS: scaling runs automatically as a separate final test leg with the selected build and analysis interpreter')
    print('PASS: fresh checkout builds once, runs all six legs, forwards paths with spaces, and clears analysis Python for the wheel leg')
    for failing_leg in names + ['ctest', 'run_scaling.py']:
        result, calls = run(extra={'FAIL_LEG': failing_leg})
        assert result.returncode == 1 and [c['name'] for c in calls] == ['build.sh', 'ctest_inventory', *names, 'ctest', 'run_scaling.py', 'generate_report.py']
    assert 'python      : PASS' in result.stdout and 'scaling     : FAIL' in result.stdout
    assert 'STAGE_RESULT\tscaling\t5' in result.stdout
    result, calls = run(extra={'REPORT_FAIL': '9'})
    assert result.returncode == 1 and calls[-1]['name'] == 'generate_report.py'
    print('PASS: reports run last with a flushed final outcome, including failed legs; rendering errors fail the suite')
    result, calls = run(extra={'BUILD_FAIL': '7'})
    assert result.returncode == 7 and [c['name'] for c in calls] == ['build.sh']
    print('PASS: initial build failure stops tests; every test-leg failure is aggregated after all legs run')
    result, calls = run(['--build-dir', str(sdk / 'existing build')])
    assert result.returncode == 0 and [c['name'] for c in calls] == ['ctest_inventory', *names, 'ctest', 'run_scaling.py', 'generate_report.py']
    scaling_call = next(c for c in calls if c['name'] == 'run_scaling.py')
    assert scaling_call['args'][scaling_call['args'].index('--binary') + 1] == str(sdk / 'existing build/examples/sls_chan/sls_chan_ex')
    for call in [calls[1], calls[2], calls[4]]:
        assert call['args'][call['args'].index('--build-dir') + 1] == str(sdk / 'existing build')
    result, calls = run(['--skip-build'])
    assert result.returncode == 0 and [c['name'] for c in calls] == ['ctest_inventory', *names, 'ctest', 'run_scaling.py', 'generate_report.py']
    assert '--skip-build' in calls[1]['args']
    print('PASS: explicit builds and --skip-build avoid initial configuration/build')
    for flag, expected in [('--help', []), ('--list-cases', ['run_param_sweep.sh']), ('--list-legs', ['run_cicd_calibration.sh'])]:
        result, calls = run([flag])
        assert result.returncode == 0 and [c['name'] for c in calls] == expected
    for flag in ['--build-dir', '--output-dir', '--case', '--leg']:
        result, calls = run([flag])
        assert result.returncode != 0 and not calls
    print('PASS: help/list queries do not build, and missing option values fail before execution')
    for flag, expected in [('--case', 'run_param_sweep.sh'), ('--leg', 'run_cicd_calibration.sh')]:
        result, calls = run([flag, 'synthetic-case'])
        assert result.returncode == 0 and [c['name'] for c in calls] == ['build.sh', expected, 'generate_report.py']
    result, calls = run(extra={'CMAKE_BUILD_PARALLEL_LEVEL': '4'})
    assert result.returncode == 0 and calls[0]['args'][calls[0]['args'].index('--jobs') + 1] == '4'
    print('PASS: filtered selections and explicit parallelism are preserved')

    for key in ['CTEST_SKIP', 'CTEST_REPORT_MISSING', 'CTEST_NO_REPORT']:
        result, calls = run(extra={key: '1'})
        assert result.returncode == 1, (key, result.stdout, result.stderr)
        assert [c['name'] for c in calls] == ['build.sh', 'ctest_inventory', *names, 'ctest', 'run_scaling.py', 'generate_report.py']
    print('PASS: skipped GPU, missing tests, missing reports, and CTest failures fail the overall run')

    for flag in ['CTEST_MISSING', 'CTEST_UNBUILT', 'CTEST_DISABLED', 'CTEST_NOT_EXECUTABLE']:
        for args in [['--build-dir', str(sdk / 'existing build')], ['--skip-build']]:
            result, calls = run(args, extra={flag: '1'})
            assert result.returncode == 1 and [c['name'] for c in calls] == ['ctest_inventory'], (flag, result.stderr, calls)
            assert 'test-enabled build' in result.stderr
    print('PASS: reused builds with missing, unbuilt, or disabled native tests fail before every regression leg')

    for name in ['gpu3gppchan_clause75', 'gpu3gppchan_clause75_gpu',
              'gpu3gppchan_ofdm_cp', 'gpu3gppchan_error_handling',
              'gpu3gppchan_isac_selection', 'gpu3gppchan_batch_timing',
              'gpu3gppchan_cicd_entrypoint']:
        result, calls = run(['--skip-build'], extra={'CTEST_MISSING': name})
        assert result.returncode == 1 and [c['name'] for c in calls] == ['ctest_inventory']
        for key in ['CTEST_REPORT_MISSING', 'CTEST_SKIP']:
            result, calls = run(extra={key: name})
            assert result.returncode == 1, (key, name, result.stdout, result.stderr)
            assert [c['name'] for c in calls] == ['build.sh', 'ctest_inventory', *names, 'ctest', 'run_scaling.py', 'generate_report.py']
    print('PASS: each native regression is required in the inventory and completed JUnit report')

    result, calls = run(extra={'DEPENDENCY_FAIL': '1'})
    recorded = list((sdk / 'gpu3gppchan_cicd_results').glob('run-*/run_cicd_all.log'))
    assert result.returncode == 1 and not calls
    assert 'Python dependency check failed' in recorded[0].read_text()
    assert 'SUITE_RESULT\t1\t' in recorded[0].read_text()
    result, calls = run(['--skip-build'], extra={'CTEST_MISSING': '1'})
    recorded = list((sdk / 'gpu3gppchan_cicd_results').glob('run-*/run_cicd_all.log'))
    assert 'native tests missing=' in recorded[0].read_text()
    # Run again without cleaning the workspace, as a CI retry would.
    retry = subprocess.run(['bash', str(component / 'test/run_cicd_all.sh'), '--skip-build'],
                           cwd=sdk, env=env, text=True, capture_output=True, timeout=20)
    assert retry.returncode == 0, retry.stderr
    assert len(list((sdk / 'gpu3gppchan_cicd_results').glob('run-*/run_cicd_all.log'))) == 2
    assert 'native tests missing=' in recorded[0].read_text()
    print('PASS: preflight failures are logged and retries preserve earlier evidence')

    # Reports must remain cancellable after finish_suite disables the EXIT trap.
    report_pids_file = Path(tmp) / 'report-worker-pids'
    report_results = Path(tmp) / 'report-cancellation'
    process = subprocess.Popen(
        ['bash', str(component / 'test/run_cicd_all.sh'), '--skip-build',
         '--output-dir', str(report_results)],
        cwd=sdk, env=dict(env, REPORT_WORKER_PIDS=str(report_pids_file)),
        text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    report_pids = []
    try:
        deadline = time.monotonic() + 10
        while not report_pids_file.exists() and process.poll() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        assert report_pids_file.exists(), 'report renderer did not start'
        report_pids = [int(pid) for pid in report_pids_file.read_text().split()]
        assert 'SUITE_RESULT\t0\t' in (report_results / 'run_cicd_all.log').read_text()
        process.send_signal(signal.SIGTERM)
        stdout, stderr = process.communicate(timeout=10)
        assert process.returncode == 143, (stdout, stderr)
        for pid in report_pids:
            stat = Path(f'/proc/{pid}/stat')
            assert not stat.exists() or stat.read_text().split()[2] == 'Z', f'report worker {pid} survived'
    finally:
        # Renderers can retain the shell's pipe FDs even after the shell dies.
        # Stop them before draining output, including on assertion failures.
        for pid in report_pids:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if process.poll() is None:
            process.kill()
        process.communicate(timeout=10)
    print('PASS: report cancellation stops the renderer and TERM-resistant descendants')

    # Exercise the real sweep runner and real GNU timeout, whose separate group
    # previously survived cancellation of the enclosing suite process group.
    shutil.copy(source / 'test/run_param_sweep.sh', component / 'test/run_param_sweep.sh')
    sanitizer = bindir / 'compute-sanitizer'
    sanitizer.write_text('#!/bin/bash\nshift 4\nexec "$@"\n')
    sanitizer.chmod(0o755)
    config = Path(tmp) / 'config.yaml'
    config.write_text('n_site: 1\nscenario: UMa\n')
    (component / 'test/apply_sweep_params.py').write_text(
        f'print("synthetic-case\\t{config}\\tsynthetic case")\n')
    worker = Path(tmp) / 'nested-worker'
    worker.write_text(f'#!{sys.executable}\n' + '''
import os, signal, subprocess, sys, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
if len(sys.argv) > 1 and sys.argv[1] == 'worker':
    with open(os.environ['WORKER_PIDS'], 'w') as output:
        output.write(f'{os.getppid()} {os.getpid()}')
else:
    subprocess.Popen([sys.executable, __file__, 'worker'])
while True:
    time.sleep(1)
''')
    worker.chmod(0o755)
    pids_file = Path(tmp) / 'worker-pids'
    Path(default_build).mkdir(parents=True, exist_ok=True)
    process = subprocess.Popen(
        ['bash', str(component / 'test/run_cicd_all.sh'), '--skip-build', '--case', 'synthetic-case'],
        cwd=sdk, env=dict(env, SLS_CHAN_EX=str(worker), WORKER_PIDS=str(pids_file)),
        text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    pids = []
    try:
        deadline = time.monotonic() + 10
        while not pids_file.exists() and process.poll() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        if not pids_file.exists() and process.poll() is not None:
            stdout, stderr = process.communicate()
            raise AssertionError(f'nested timeout workload did not start: {stdout}\n{stderr}')
        assert pids_file.exists(), 'nested timeout workload did not start'
        pids = [int(pid) for pid in pids_file.read_text().split()]
        process.send_signal(signal.SIGTERM)
        stdout, stderr = process.communicate(timeout=10)
        assert process.returncode == 143, (stdout, stderr)
        for pid in pids:
            stat = Path(f'/proc/{pid}/stat')
            assert not stat.exists() or stat.read_text().split()[2] == 'Z', f'worker {pid} survived'
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate()
        for pid in pids:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    print('PASS: cancellation kills nested TERM-resistant workers under real GNU timeout')

    # Exercise the actual package entrypoint with a prepared interpreter. The pytest
    # mock never touches the GPU or imports the wheel.
    shutil.copy(source / 'test/run_python_tests.sh', component / 'test/run_python_tests.sh')
    package_python = Path(tmp) / 'package-python'
    package_python.write_text(f'#!{sys.executable}\n' + """
import json, os, sys
with open(os.environ['CHECK_LOG'], 'a') as stream:
    stream.write(json.dumps(sys.argv[1:]) + '\\n')
if sys.argv[1:3] == ['-m', 'pytest']:
    sys.exit(int(os.environ.get('PACKAGE_FAIL', '0')))
raise AssertionError('Package runner must only invoke pytest')
""")
    package_python.chmod(0o755)
    def run_package(
        args: Sequence[str] = (),
        extra: Mapping[str, str] | None = None,
    ) -> tuple[subprocess.CompletedProcess[str], list[list[str]]]:
        log.unlink(missing_ok=True)
        result = subprocess.run(
            ['bash', str(component / 'test/run_python_tests.sh'), *args],
            env=dict(env, PYTHON_BIN=str(package_python), **(extra or {})),
            text=True, capture_output=True, timeout=10)
        calls = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        return result, calls
    result, calls = run_package(extra={'GPU3GPPCHAN_SCALING_BINARY': '/missing/sls_chan_ex'})
    assert result.returncode == 0 and len(calls) == 1 and calls[0][:2] == ['-m', 'pytest']
    result, calls = run_package(extra={'PACKAGE_FAIL': '2'})
    assert result.returncode == 2 and len(calls) == 1
    print('PASS: package tests do not require a benchmark executable and preserve pytest failures')
