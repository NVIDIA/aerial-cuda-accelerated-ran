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

"""Common numeric campaign reporting retains family callbacks and ordered counts."""

from argparse import Namespace

from aerial_lls.regression.gentv_runner import GentvCampaignRunner, GentvDispatchOutcome


def test_numeric_campaign_selects_in_catalog_order_without_mutating_worker_arguments(
    monkeypatch, capsys
):
    args = Namespace(
        caseSet=[5, 1],
        caseSetLabel="5 1",
        subset=[1, 2],
        workers=1,
        torch_threads=1,
        mode="both",
        custom="preserve",
    )
    before = vars(args).copy()
    seen = []

    def dispatch(self, cases, **kwargs):
        assert kwargs["worker_arguments"]["custom"] == "preserve"
        assert kwargs["worker_arguments"]["caseSet"] == []
        return GentvDispatchOutcome(
            cases, tuple(kwargs["local_runner"](case) for case in cases)
        )

    monkeypatch.setattr(GentvCampaignRunner, "dispatch_numeric_cases", dispatch)
    result = GentvCampaignRunner().execute_numeric_campaign(
        args,
        available=(1, 2, 5),
        worker_module="synthetic.family",
        run_case=lambda case, actual_args: (
            seen.append((case, actual_args)),
            (1, int(case == 5), 1, 0),
        )[1],
        header=lambda: print("Family header"),
        separator="---",
        emit_report=True,
    )
    assert result == (2, 1, 2, 0)
    assert [case for case, _args in seen] == [1, 5]
    assert all(actual_args is args for _case, actual_args in seen)
    assert vars(args) == before
    output = capsys.readouterr().out
    assert output.startswith("Family header\n---\n")
    assert (
        "Total Compliance TC = 2, PASS = 1, FAIL = 1, Total TV generated = 2\n"
        in output
    )
