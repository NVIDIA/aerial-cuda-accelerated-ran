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

"""A fake nvidia-smi that keeps GPU state in a file, shared by the MIG script tests."""
import json
import os
from pathlib import Path
import tempfile
from typing import Any
import unittest

PHASE4_SCRIPTS = Path(__file__).resolve().parents[1]
SCRIPT = PHASE4_SCRIPTS / 'mig_gpu.sh'
AI_GPU = 'GPU-00000000-1111-2222-3333-aaaaaaaaaaaa'
RAN_GPU = 'GPU-00000000-1111-2222-3333-bbbbbbbbbbbb'
MIG_DEVICE = 'MIG-00000000-1111-2222-3333-cccccccccccc'
RAN_BDF = '00000002:06:00.0'  # nvidia-smi spells the domain with eight digits

# Output formats copied from nvidia-smi on an RTX PRO 4500.
FAKE_NVIDIA_SMI = r'''#!/usr/bin/env python3
import json, sys
STATE_FILE = __STATE_FILE__
state = json.load(open(STATE_FILE))
args = sys.argv[1:]
log = state.setdefault('calls', [])
log.append(args)

def save():
    json.dump(state, open(STATE_FILE, 'w'))

def find(selector):
    for index, gpu in enumerate(state['gpus']):
        if selector in (str(index), gpu['uuid'], gpu['bdf'], gpu['bdf'][4:]):
            gpu['index'] = index
            return gpu
    sys.stderr.write("No devices were found\n")
    save(); sys.exit(6)

def done(code=0):
    save(); sys.exit(code)

if args[:1] == ['-L']:
    for index, gpu in enumerate(state['gpus']):
        print(f"GPU {index}: Fake RTX (UUID: {gpu['uuid']})")
        if gpu['mig_current'] == 'Enabled' and gpu['instances'] and gpu['compute']:
            print(f"  MIG {gpu['instances'][0]['profile']}     Device  0: (UUID: {gpu['mig_uuid']})")
    done()

if args[:1] == ['--query-gpu=uuid']:
    for gpu in state['gpus']:
        print(gpu['uuid'])
    done()

if args[:1] == ['-i']:
    gpu = find(args[1])
    rest = args[2:]
    if rest and rest[0].startswith('--query-gpu='):
        key = {'uuid': 'uuid', 'name': 'name', 'mig.mode.current': 'mig_current', 'mig.mode.pending': 'mig_pending'}[rest[0].split('=')[1]]
        print(gpu[key])
        done()
    if rest[:1] == ['-mig']:
        if state.get('refuse_mig_change'):
            sys.stderr.write("Unable to modify MIG mode\n"); done(1)
        want = 'Enabled' if rest[1] == '1' else 'Disabled'
        gpu['mig_pending'] = want
        if not state.get('defer_mig_change'):
            gpu['mig_current'] = want
        done()

if args[:1] == ['mig']:
    gpu = find(args[2])
    op = args[3]
    if gpu['mig_current'] != 'Enabled':
        sys.stderr.write("Unable to enumerate: MIG mode not enabled\n"); done(6)
    if op == '-lgi':
        if not gpu['instances']:
            print("No GPU instances found: Not Found"); done(6)
        print("+-----+\n| GPU instances:   |\n| GPU   Name               Profile  Instance   Placement  |")
        print("|                            ID       ID       Start:Size |\n|=======|")
        for inst in gpu['instances']:
            print(f"|   {gpu['index']}  MIG {inst['profile']:<12}   5        {inst['id']}          0:3     |")
        print("+-----+")
        done()
    if op == '-lci':
        if not (gpu['instances'] and gpu['compute']):
            print("No compute instances found: Not Found"); done(6)
        print("| Compute instances:  |\n|=======|")
        for inst in gpu['instances']:
            print(f"|   {gpu['index']}      {inst['id']}       MIG {inst['profile']:<12}   0         0          0:1     |")
        done()
    if op == '-lgip':
        print("|   1  MIG 1g.16gb       5     3/3      16.0       No     36     1     1   |")
        done()
    if op in ('-dci', '-dgi'):
        if state.get('held_attempts', 0) > 0 or state.get('held_forever'):
            state['held_attempts'] = max(0, state.get('held_attempts', 0) - 1) if op == '-dgi' else state.get('held_attempts', 0)
            sys.stderr.write("In use by another client\n"); done(19)
        if op == '-dci':
            gpu['compute'] = False
        else:
            gpu['instances'] = []
        done()
    if op == '-cgi':
        if state.get('refuse_create'):
            sys.stderr.write("Insufficient resources\n"); done(1)
        gpu['instances'] = [{'profile': args[4], 'id': 1}]
        gpu['compute'] = True
        gpu['mig_uuid'] = state['mig_uuid']
        done()

sys.stderr.write("fake nvidia-smi: unsupported " + repr(args) + "\n")
sys.exit(99)
'''

FAKE_SUDO = '#!/bin/bash\n[[ "$1" == -n ]] && shift\nexec "$@"\n'

# One GPU as the fake nvidia-smi stores it.
GpuState = dict[str, Any]


def gpu(uuid: str, bdf: str, current: str = 'Disabled', pending: str = 'Disabled',
        instances: list[dict[str, Any]] | None = None, compute: bool = False) -> GpuState:
    return {'uuid': uuid, 'bdf': bdf, 'mig_current': current, 'mig_pending': pending,
            'instances': instances or [], 'compute': compute, 'mig_uuid': MIG_DEVICE, 'name': 'Fake RTX'}


class FakeNvidiaSmiTestCase(unittest.TestCase):
    """Base class: a fake nvidia-smi and sudo first on PATH, GPU state in a file."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.state_file = self.root / 'state.json'
        (self.root / 'nvidia-smi').write_text(
            FAKE_NVIDIA_SMI.replace('__STATE_FILE__', repr(str(self.state_file))))
        (self.root / 'sudo').write_text(FAKE_SUDO)
        for tool in ('nvidia-smi', 'sudo'):
            (self.root / tool).chmod(0o755)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def set_state(self, gpus: list[GpuState], **flags: Any) -> None:
        self.state_file.write_text(json.dumps(dict(gpus=gpus, mig_uuid=MIG_DEVICE, **flags)))

    def state(self) -> dict[str, Any]:
        state: dict[str, Any] = json.loads(self.state_file.read_text())
        return state

    def tool_env(self, mgx: bool = True) -> dict[str, str]:
        env = dict(os.environ, PATH=f'{self.root}:{os.environ["PATH"]}')
        env.pop('CUPHY_HOST_TYPE', None)
        if mgx:
            env['CUPHY_HOST_TYPE'] = '_MGX1'
        return env

    def mutating_calls(self) -> list[list[str]]:
        """nvidia-smi calls that change GPU state."""
        changing = ('-mig', '-cgi', '-dci', '-dgi')
        return [c for c in self.state()['calls'] if any(a in changing for a in c)]

    def two_gpus(self, **ran: Any) -> list[GpuState]:
        """AI GPU first, RAN GPU second, as on MGX ARC Pro."""
        return [gpu(AI_GPU, '00000000:06:00.0'), gpu(RAN_GPU, RAN_BDF, **ran)]
