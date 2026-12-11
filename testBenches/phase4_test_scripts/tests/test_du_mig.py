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

"""Tests for du_mig.sh (DU and TestMAC sides) against a fake nvidia-smi and real yq.

Run: python3 testBenches/phase4_test_scripts/tests/test_du_mig.py
"""
import json
from pathlib import Path
import subprocess
import unittest

from fake_nvidia_smi import AI_GPU, MIG_DEVICE, PHASE4_SCRIPTS, RAN_BDF, RAN_GPU, FakeNvidiaSmiTestCase, GpuState, gpu

AI_MIG_DEVICE = 'MIG-00000000-1111-2222-3333-dddddddddddd'
INSTANCE = [{'profile': '1g.16gb', 'id': 1}]

CUPHY_YAML = 'cuphydriver_config:\n  gpus: [1]\n  nics:\n    - gpu: 1\n    - gpu: 1\ntransport:\n  shm_config:\n    cuda_device_id: 1\n'
TRANSPORT_YAML = 'transport:\n  shm_config:\n    cuda_device_id: 1\n'

# Runs a snippet with the libraries sourced, as run2_cuPHYcontroller.sh does.
# The wait constants are shortened so failure paths do not take a minute.
HARNESS = '''
source "$SCRIPT_DIR/select_du_gpu.sh"
source "$SCRIPT_DIR/du_mig.sh"
_DU_MIG_READY_FILE="$READY_FILE"
_DU_MIG_START_RESET_WAIT=2
_DU_MIG_EXIT_RESET_WAIT=2
_DU_MIG_READY_WAIT=4
export DU_GPU_INDEX=1
'''


class DuMigTests(FakeNvidiaSmiTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.ready = self.root / 'ready'
        self.cuphy, self.l2a, self.testmac = (self.root / n for n in ('cuphy.yaml', 'l2a.yaml', 'testmac.yaml'))
        self.cuphy.write_text(CUPHY_YAML)
        self.l2a.write_text(TRANSPORT_YAML)
        self.testmac.write_text(TRANSPORT_YAML)

    def run_snippet(self, snippet: str, mgx: bool = True) -> subprocess.CompletedProcess[str]:
        env = dict(self.tool_env(mgx), SCRIPT_DIR=str(PHASE4_SCRIPTS), READY_FILE=str(self.ready))
        return subprocess.run(['bash', '-ec', HARNESS + snippet], env=env, text=True,
                              capture_output=True, timeout=60)

    def enter(self) -> str:
        return (f'du_mig_require_whole_gpu && du_mig_enter 1g.16gb {self.cuphy} {self.l2a} {self.testmac}')

    def yaml_value(self, path: Path, expression: str) -> list[str]:
        return subprocess.run(['yq', expression, str(path)], text=True, capture_output=True,
                              check=True).stdout.split()

    # --- start of every test -------------------------------------------------

    def test_clean_gpu_passes_the_start_check_without_changes(self) -> None:
        self.set_state(self.two_gpus())
        self.ready.write_text('stale\n')
        result = self.run_snippet('du_mig_require_whole_gpu')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.mutating_calls(), [])
        self.assertFalse(self.ready.exists(), 'a stale ready file must not outlive the start check')

    def test_leftover_mig_is_reset_and_the_other_gpu_is_untouched(self) -> None:
        gpus = self.two_gpus(current='Enabled', pending='Enabled', instances=INSTANCE, compute=True)
        gpus[0].update(mig_current='Enabled', mig_pending='Enabled', instances=INSTANCE, compute=True,
                       mig_uuid=AI_MIG_DEVICE)
        self.set_state(gpus)
        result = self.run_snippet('du_mig_require_whole_gpu')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('resetting it', result.stdout)
        state = self.state()['gpus']
        self.assertEqual((state[1]['mig_current'], state[1]['instances']), ('Disabled', []))
        self.assertEqual((state[0]['mig_current'], len(state[0]['instances'])), ('Enabled', 1))

    def test_start_check_fails_loudly_when_the_reset_cannot_complete(self) -> None:
        self.set_state(self.two_gpus(current='Enabled', pending='Enabled', instances=INSTANCE, compute=True),
                       held_forever=True)
        result = self.run_snippet('du_mig_require_whole_gpu')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('MIG_RESET_FAILED', result.stderr)

    def test_start_check_passes_on_a_gpu_without_mig_support(self) -> None:
        self.set_state([gpu(AI_GPU, '00000000:06:00.0'), gpu(RAN_GPU, RAN_BDF, current='[N/A]', pending='[N/A]')])
        self.assertEqual(self.run_snippet('du_mig_require_whole_gpu').returncode, 0)
        self.assertEqual(self.mutating_calls(), [])

    # --- entering MIG --------------------------------------------------------

    def test_enter_makes_the_instance_device_zero_and_points_every_yaml_at_it(self) -> None:
        self.set_state(self.two_gpus())
        result = self.run_snippet(self.enter() + '; echo "VISIBLE=$CUDA_VISIBLE_DEVICES INDEX=$DU_GPU_INDEX"')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f'VISIBLE={MIG_DEVICE} INDEX=0', result.stdout)
        self.assertEqual(self.yaml_value(self.cuphy, '.cuphydriver_config.gpus[]'), ['0'])
        self.assertEqual(self.yaml_value(self.cuphy, '.cuphydriver_config.nics[].gpu'), ['0', '0'])
        for path in (self.l2a, self.testmac):
            self.assertEqual(self.yaml_value(path, '.transport.shm_config.cuda_device_id'), ['0'])
        state = self.state()['gpus']
        self.assertEqual((state[0]['mig_current'], state[1]['mig_current']), ('Disabled', 'Enabled'))

    def test_enter_fails_when_the_gpu_is_not_the_mgx_ran_gpu(self) -> None:
        self.set_state(self.two_gpus())
        result = self.run_snippet(self.enter(), mgx=False)
        self.assertNotEqual(result.returncode, 0)

    # --- publishing and leaving ----------------------------------------------

    def test_publish_writes_the_uuid_atomically(self) -> None:
        self.set_state(self.two_gpus())
        result = self.run_snippet(self.enter() + '; du_mig_publish')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.ready.read_text().strip(), MIG_DEVICE)
        self.assertEqual([p.name for p in self.root.glob('ready.*')], [])

    def test_leave_resets_the_ran_gpu_not_device_zero_and_removes_the_ready_file(self) -> None:
        gpus = self.two_gpus()
        gpus[0].update(mig_current='Enabled', mig_pending='Enabled', instances=INSTANCE, compute=True,
                       mig_uuid=AI_MIG_DEVICE)  # the AI workload's own MIG on the other GPU
        self.set_state(gpus)
        result = self.run_snippet(self.enter() + '; du_mig_publish; du_mig_leave; echo "INDEX_AT_LEAVE=$DU_GPU_INDEX"')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('INDEX_AT_LEAVE=0', result.stdout)  # leave must not trust this index
        state = self.state()['gpus']
        self.assertEqual((state[1]['mig_current'], state[1]['instances']), ('Disabled', []))
        self.assertEqual((state[0]['mig_current'], len(state[0]['instances'])), ('Enabled', 1))
        self.assertFalse(self.ready.exists())

    def test_leave_fails_loudly_when_another_client_never_lets_go(self) -> None:
        self.set_state(self.two_gpus())
        result = self.run_snippet(self.enter() + '; du_mig_publish; echo HOLD >&2')
        self.assertEqual(result.returncode, 0, result.stderr)
        state = self.state()
        state['held_forever'] = True
        self.state_file.write_text(json.dumps(state))
        result = self.run_snippet('DU_MIG_PARENT_GPU=' + RAN_GPU + '; du_mig_leave')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('MIG_RESET_FAILED', result.stderr)


    # --- TestMAC side ----------------------------------------------------------

    def live_instance(self) -> list[GpuState]:
        """The RAN GPU as the DU leaves it after du_mig_enter."""
        return self.two_gpus(current='Enabled', pending='Enabled', instances=INSTANCE, compute=True)

    def test_testmac_uses_the_published_live_instance_as_device_zero(self) -> None:
        self.set_state(self.live_instance())
        self.ready.write_text(MIG_DEVICE + '\n')
        result = self.run_snippet(f'du_mig_await && du_mig_point_testmac_at {self.testmac}; '
                                  'echo "VISIBLE=$CUDA_VISIBLE_DEVICES INDEX=$DU_GPU_INDEX"')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f'VISIBLE={MIG_DEVICE} INDEX=0', result.stdout)
        self.assertEqual(self.yaml_value(self.testmac, '.transport.shm_config.cuda_device_id'), ['0'])
        self.assertEqual(self.yaml_value(self.cuphy, '.cuphydriver_config.gpus[]'), ['1'],
                         'TestMAC must leave the DU-owned YAMLs alone')
        self.assertEqual(self.mutating_calls(), [])

    def test_testmac_waits_for_a_late_publish(self) -> None:
        self.set_state(self.live_instance())
        result = self.run_snippet(f'(sleep 2; echo {MIG_DEVICE} > "$READY_FILE") & '
                                  'du_mig_await; echo "VISIBLE=$CUDA_VISIBLE_DEVICES"')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f'VISIBLE={MIG_DEVICE}', result.stdout)

    def test_testmac_ignores_a_file_whose_instance_is_gone(self) -> None:
        self.set_state(self.two_gpus())  # MIG off: the file is left from an aborted run
        self.ready.write_text(MIG_DEVICE + '\n')
        result = self.run_snippet('du_mig_await')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(f'published {MIG_DEVICE}', result.stderr)
        self.assertIn('not a child of the RAN GPU', result.stderr, 'the failure must say which check failed')

    def test_testmac_names_the_instance_it_saw_after_the_du_removes_the_file(self) -> None:
        # CI: TestMAC cannot use the published instance, then the DU stops and removes the file.
        self.set_state(self.two_gpus())
        self.ready.write_text(MIG_DEVICE + '\n')
        result = self.run_snippet('(sleep 1; rm -f "$READY_FILE") & du_mig_await')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(f'published {MIG_DEVICE}', result.stderr)
        self.assertNotIn('did not publish', result.stderr)

    def test_testmac_ignores_an_instance_of_the_other_gpu(self) -> None:
        gpus = self.two_gpus()
        gpus[0].update(mig_current='Enabled', mig_pending='Enabled', instances=INSTANCE, compute=True,
                       mig_uuid=AI_MIG_DEVICE)
        self.set_state(gpus)
        self.ready.write_text(AI_MIG_DEVICE + '\n')
        self.assertNotEqual(self.run_snippet('du_mig_await').returncode, 0)

    def test_testmac_gives_up_when_nothing_is_published(self) -> None:
        self.set_state(self.live_instance())
        result = self.run_snippet('du_mig_await')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('did not publish a MIG instance', result.stderr)


if __name__ == '__main__':
    unittest.main()
