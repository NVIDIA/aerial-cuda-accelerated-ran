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

"""Tests for mig_gpu.sh against a fake nvidia-smi that keeps GPU state in a file.

Run: python3 testBenches/phase4_test_scripts/tests/test_mig_gpu.py
"""
import subprocess
import unittest

from fake_nvidia_smi import MIG_DEVICE, RAN_BDF, RAN_GPU, SCRIPT, FakeNvidiaSmiTestCase, gpu

class MigGpuTests(FakeNvidiaSmiTestCase):
    def run_script(self, *args: str, mgx: bool = True) -> subprocess.CompletedProcess[str]:
        env = self.tool_env(mgx)
        return subprocess.run(['bash', str(SCRIPT), *args], env=env, text=True,
                              capture_output=True, timeout=60)

    # --- target selection --------------------------------------------------

    def test_mgx_default_target_is_the_ran_gpu_and_never_the_other(self) -> None:
        self.set_state(self.two_gpus())
        result = self.run_script('--enable', '1g.16gb')
        self.assertEqual(result.returncode, 0, result.stderr)
        state = self.state()
        self.assertEqual(state['gpus'][0]['mig_current'], 'Disabled')
        self.assertEqual(state['gpus'][1]['mig_current'], 'Enabled')

    def test_single_gpu_host_uses_its_only_gpu(self) -> None:
        self.set_state([gpu(RAN_GPU, RAN_BDF)])
        self.assertEqual(self.run_script('--enable', '1g.16gb', mgx=False).returncode, 0)

    def test_multi_gpu_host_that_is_not_mgx_requires_gpu_option(self) -> None:
        self.set_state(self.two_gpus())
        result = self.run_script('--reset', mgx=False)
        self.assertEqual(result.returncode, 1)
        self.assertIn('MIG_RESET_FAILED', result.stderr)
        self.assertEqual(self.mutating_calls(), [])

    def test_gpu_option_selects_by_index(self) -> None:
        self.set_state(self.two_gpus())
        self.assertEqual(self.run_script('--enable', '1g.16gb', '--gpu', '0', mgx=False).returncode, 0)
        self.assertEqual(self.state()['gpus'][0]['mig_current'], 'Enabled')

    # --- enable ------------------------------------------------------------

    def test_enable_prints_only_the_mig_uuid_on_stdout(self) -> None:
        self.set_state(self.two_gpus())
        result = self.run_script('--enable', '1g.16gb')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), MIG_DEVICE)

    def test_enable_refuses_a_gpu_that_is_not_clean(self) -> None:
        self.set_state(self.two_gpus(current='Enabled', pending='Enabled',
                                     instances=[{'profile': '1g.16gb', 'id': 1}], compute=True))
        result = self.run_script('--enable', '1g.16gb')
        self.assertEqual(result.returncode, 1)
        self.assertIn('run --reset first', result.stderr)
        self.assertEqual(self.mutating_calls(), [])

    def test_enable_fails_when_the_driver_defers_the_mode_change(self) -> None:
        self.set_state(self.two_gpus(), defer_mig_change=True)
        result = self.run_script('--enable', '1g.16gb')
        self.assertEqual(result.returncode, 1)
        self.assertIn('deferred', result.stderr)
        self.assertFalse(any('-cgi' in c for c in self.state()['calls']))

    def test_enable_fails_when_the_profile_is_not_offered(self) -> None:
        self.set_state(self.two_gpus())
        result = self.run_script('--enable', '3g.48gb')
        self.assertEqual(result.returncode, 1)
        self.assertIn('not offered', result.stderr)

    def test_enable_fails_when_instance_creation_fails(self) -> None:
        self.set_state(self.two_gpus(), refuse_create=True)
        result = self.run_script('--enable', '1g.16gb')
        self.assertEqual(result.returncode, 1)
        self.assertIn('MIG_ENABLE_FAILED', result.stderr)

    # --- check -------------------------------------------------------------

    def test_check_off_passes_on_a_clean_gpu_without_changing_it(self) -> None:
        self.set_state(self.two_gpus())
        self.assertEqual(self.run_script('--check', 'off').returncode, 0)
        self.assertEqual(self.mutating_calls(), [])

    def test_check_off_fails_when_mig_is_on(self) -> None:
        self.set_state(self.two_gpus(current='Enabled', pending='Enabled'))
        result = self.run_script('--check', 'off')
        self.assertEqual(result.returncode, 1)
        self.assertIn('not MIG-off', result.stderr)

    def test_check_off_fails_when_a_change_is_pending(self) -> None:
        self.set_state(self.two_gpus(current='Disabled', pending='Enabled'))
        self.assertEqual(self.run_script('--check', 'off').returncode, 1)

    # --- reset -------------------------------------------------------------

    def test_reset_on_a_clean_gpu_does_nothing(self) -> None:
        self.set_state(self.two_gpus())
        self.assertEqual(self.run_script('--reset').returncode, 0)
        self.assertEqual(self.mutating_calls(), [])

    def test_reset_removes_instances_and_turns_mig_off(self) -> None:
        self.set_state(self.two_gpus(current='Enabled', pending='Enabled',
                                     instances=[{'profile': '1g.16gb', 'id': 1}], compute=True))
        result = self.run_script('--reset')
        self.assertEqual(result.returncode, 0, result.stderr)
        ran = self.state()['gpus'][1]
        self.assertEqual((ran['mig_current'], ran['mig_pending'], ran['instances']), ('Disabled', 'Disabled', []))

    def test_reset_handles_mig_on_with_no_instances(self) -> None:
        self.set_state(self.two_gpus(current='Enabled', pending='Enabled'))
        self.assertEqual(self.run_script('--reset').returncode, 0)
        self.assertEqual(self.state()['gpus'][1]['mig_current'], 'Disabled')

    def test_reset_while_a_client_holds_the_instance_fails_loudly_and_requests_no_mode_change(self) -> None:
        self.set_state(self.two_gpus(current='Enabled', pending='Enabled',
                                     instances=[{'profile': '1g.16gb', 'id': 1}], compute=True),
                       held_forever=True)
        result = self.run_script('--reset')
        self.assertEqual(result.returncode, 1)
        self.assertIn('MIG_RESET_FAILED: GPU instances remain', result.stderr)
        self.assertFalse(any('-mig' in c for c in self.state()['calls']),
                         'a mode change with instances left could stay pending behind a GPU reset')

    def test_reset_wait_retries_until_the_client_lets_go(self) -> None:
        self.set_state(self.two_gpus(current='Enabled', pending='Enabled',
                                     instances=[{'profile': '1g.16gb', 'id': 1}], compute=True),
                       held_attempts=2)
        result = self.run_script('--reset', '--wait', '30')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.state()['gpus'][1]['mig_current'], 'Disabled')

    def test_reset_wait_gives_up_when_the_client_never_lets_go(self) -> None:
        self.set_state(self.two_gpus(current='Enabled', pending='Enabled',
                                     instances=[{'profile': '1g.16gb', 'id': 1}], compute=True),
                       held_forever=True)
        result = self.run_script('--reset', '--wait', '3')
        self.assertEqual(result.returncode, 1)
        self.assertIn('MIG_RESET_FAILED', result.stderr)

    def test_reset_fails_loudly_when_the_mode_change_is_deferred(self) -> None:
        self.set_state(self.two_gpus(current='Enabled', pending='Enabled'), defer_mig_change=True)
        result = self.run_script('--reset')
        self.assertEqual(result.returncode, 1)
        self.assertIn('MIG_RESET_FAILED: MIG still on', result.stderr)

    def test_reset_clears_a_pending_enable_left_by_an_earlier_run(self) -> None:
        self.set_state(self.two_gpus(current='Disabled', pending='Enabled'))
        self.assertEqual(self.run_script('--reset').returncode, 0)
        self.assertEqual(self.state()['gpus'][1]['mig_pending'], 'Disabled')

    def test_reset_never_touches_the_other_gpu(self) -> None:
        gpus = self.two_gpus(current='Enabled', pending='Enabled')
        gpus[0].update(mig_current='Enabled', mig_pending='Enabled',
                       instances=[{'profile': '1g.16gb', 'id': 1}], compute=True)
        self.set_state(gpus)
        self.assertEqual(self.run_script('--reset').returncode, 0)
        other = self.state()['gpus'][0]
        self.assertEqual((other['mig_current'], len(other['instances'])), ('Enabled', 1))

    # --- GPUs without MIG support ------------------------------------------

    def test_gpu_without_mig_support_passes_check_and_reset_without_changes(self) -> None:
        self.set_state([gpu(RAN_GPU, RAN_BDF, current='[N/A]', pending='[N/A]')])
        for action in (['--check', 'off'], ['--reset']):
            with self.subTest(action=action):
                self.assertEqual(self.run_script(*action, mgx=False).returncode, 0)
        self.assertEqual(self.mutating_calls(), [])

    def test_enable_refuses_a_gpu_without_mig_support(self) -> None:
        self.set_state([gpu(RAN_GPU, RAN_BDF, current='[N/A]', pending='[N/A]')])
        result = self.run_script('--enable', '1g.16gb', mgx=False)
        self.assertEqual(result.returncode, 1)
        self.assertIn('does not support MIG', result.stderr)

    # --- status and usage --------------------------------------------------

    def test_status_lists_gpu_and_compute_instances_and_the_mig_device(self) -> None:
        self.set_state(self.two_gpus(current='Enabled', pending='Enabled',
                                     instances=[{'profile': '1g.16gb', 'id': 1}], compute=True))
        result = self.run_script('--status')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('Compute instances:', result.stderr)
        self.assertIn('MIG 1g.16gb', result.stderr.split('\nCompute instances:\n', 1)[1])
        self.assertIn(MIG_DEVICE, result.stderr)

    def test_status_with_mig_on_and_no_instances_reports_none(self) -> None:
        self.set_state(self.two_gpus(current='Enabled', pending='Enabled'))
        result = self.run_script('--status')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr.count('  none'), 2)

    def test_reset_with_mig_on_and_no_instances_destroys_nothing(self) -> None:
        self.set_state(self.two_gpus(current='Enabled', pending='Enabled'))
        result = self.run_script('--reset')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn('Not Found', result.stderr)
        self.assertEqual([c for c in self.mutating_calls() if '-dci' in c or '-dgi' in c], [])

    def test_status_changes_nothing(self) -> None:
        self.set_state(self.two_gpus(current='Enabled', pending='Enabled',
                                     instances=[{'profile': '1g.16gb', 'id': 1}], compute=True))
        result = self.run_script('--status')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('current=Enabled', result.stderr)
        self.assertEqual(self.mutating_calls(), [])

    def test_usage_errors_exit_2(self) -> None:
        self.set_state(self.two_gpus())
        for args in ([], ['--enable'], ['--enable', 'bogus'], ['--check', 'on'],
                     ['--wait', '5', '--status'], ['--frobnicate']):
            with self.subTest(args=args):
                self.assertEqual(self.run_script(*args).returncode, 2)


if __name__ == '__main__':
    unittest.main()
