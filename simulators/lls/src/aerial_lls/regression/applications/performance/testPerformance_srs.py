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

"""LLS SRS performance CLI using the prepared GPU workflow."""

from __future__ import annotations

import argparse

from aerial_lls.regression.applications.gentv.testCompGenTV_pucch import _Tee as _Tee
from aerial_lls.regression.parallel_cases import (
    resolve_cli_device as resolve_cli_device,
)
from aerial_lls.regression.parallel_cases import (
    validate_workers,
    worker_device,
)
from aerial_lls.runtime import ExecutionPolicy
from aerial_lls.srs import (
    performance_case_ids,
    resolve_performance_case,
)
from aerial_lls.srs.performance import (
    performance_slot_inputs,
    run_srs_performance_sweep,
)


def _parse(value):
    if isinstance(value, (list, tuple)) and len(value) == 1:
        value = value[0]
    if value in ("full", "compact", None):
        return list(performance_case_ids())
    if value == "selected":
        return []
    values = [value] if isinstance(value, (int, str)) else list(value)
    output = []
    for raw in values:
        for token in str(raw).split(","):
            if "-" in token:
                a, b = map(int, token.split("-", 1))
                output.extend(range(a, b + 1))
            else:
                output.append(int(token))
    return output


_slot_inputs = performance_slot_inputs


def _one(case, offset, args) -> int:
    policy = ExecutionPolicy(
        device=args.device,
        fidelity=args.fidelity,
        precision=args.precision,
        noise_backend=args.noise_backend,
        torch_threads=args.torch_threads,
    )
    point = run_srs_performance_sweep(
        case,
        (float(offset),),
        frames=args.frames,
        channel_type=args.channel,
        policy=policy,
    )[0]
    config = point.config
    p = config.case.pdus[0]
    print(
        f"{case:4d} {p.rnti:4d} {p.antenna_ports:2d} {p.symbols:2d} {p.repetitions:4d} {p.start_symbol:4d} {p.configuration_index:4d} {p.sequence_id:4d} {p.bandwidth_index:4d} {p.comb_size:4d} {p.comb_offset:4d} {p.cyclic_shift:4d} {config.row.required_snr_db:4.0f} {int(point.detected):4d} {float(offset)} {point.snr_error_db:4.1f} {point.timing_error_microseconds:5.2f} {point.hest_error_db:5.1f}"
    )
    return int(not point.detected)


def _worker(case, offset, arguments):
    args = argparse.Namespace(**arguments)
    args.device = worker_device(args.device)
    return _one(case, offset, args)


def testPerformance_srs(
    caseSet="full",
    chanType="AWGN",
    N_frame=1,
    SNR_offset=0,
    batchsimCfg=None,
    *,
    workers=1,
    _emit_header=True,
    _emit_footer=True,
    _device="cuda:0",
    _fidelity="fast",
    _precision="fp32",
    _noise_backend="torch",
    _torch_threads=1,
):
    if batchsimCfg is not None and int(getattr(batchsimCfg, "batchsimMode", 0)):
        raise NotImplementedError("SRS batchsim YAML generation is not migrated")
    cases = _parse(caseSet)
    offsets = (
        list(SNR_offset)
        if isinstance(SNR_offset, (list, tuple))
        else [float(SNR_offset)]
    )
    _unused_args = argparse.Namespace(
        frames=N_frame,
        channel=chanType,
        device=_device,
        fidelity=_fidelity,
        precision=_precision,
        noise_backend=_noise_backend,
        torch_threads=_torch_threads,
    )
    validate_workers(workers)
    if _emit_header:
        print("Test SRS detection:")
        print(
            "TC#  rnti  Nap nSym  Nrep sym0 cfgIdx seqId bwIdx cmbSz cmbOffset cs  SNR det SNRoffset snrErrDb toErrUs hestErrDb"
        )
    from aerial_lls.regression.applications.performance.run_perfsim import (
        PerformanceTask,
    )
    from aerial_lls.regression.performance_campaign import (
        run_performance_compatibility_campaign,
    )

    tasks = tuple(
        PerformanceTask(
            family_id=0,
            channel="srs",
            case_id=case,
            family=f"{chanType} detection",
            metric="detection failure",
            target=0.0,
            required_snr_db=resolve_performance_case(case).row.required_snr_db,
            trials_per_frame=1,
            frames=N_frame,
            srs_channel=chanType,
        )
        for case in cases
    )
    policy = ExecutionPolicy(
        device=_device,
        fidelity=_fidelity,
        precision=_precision,
        noise_backend=_noise_backend,
        torch_threads=_torch_threads,
    )
    projected = run_performance_compatibility_campaign(
        tasks,
        tuple(tuple(float(value) for value in offsets) for _task in tasks),
        execution_policy=policy,
        workers=workers,
        identity=f"testPerformance-srs-{chanType.lower()}",
    )
    failed = 0
    total = len(cases) * len(offsets)
    for case, case_result in zip(cases, projected, strict=True):
        config = resolve_performance_case(case)
        p = config.case.pdus[0]
        for offset, result, accepted in zip(
            offsets, case_result.points, case_result.accepted, strict=True
        ):
            details = result.details
            failed += int(not accepted)
            print(
                f"{case:4d} {p.rnti:4d} {p.antenna_ports:2d} {p.symbols:2d} {p.repetitions:4d} {p.start_symbol:4d} {p.configuration_index:4d} {p.sequence_id:4d} {p.bandwidth_index:4d} {p.comb_size:4d} {p.comb_offset:4d} {p.cyclic_shift:4d} {config.row.required_snr_db:4.0f} {int(bool(details.detected)):4d} {float(offset)} {float(details.snr_error_db):4.1f} {float(details.timing_error_microseconds):5.2f} {float(details.hest_error_db):5.1f}"
            )
    if _emit_footer:
        print(f"Total TC = {total}, PASS = {total - failed}, FAIL = {failed}\n")
    return total, failed


__all__ = ["testPerformance_srs"]
