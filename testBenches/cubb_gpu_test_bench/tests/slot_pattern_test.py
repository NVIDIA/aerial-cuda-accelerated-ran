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

"""Exercise real preparation with equal TV counts and moved physical slot masks.

PHY cases enable reference checking. The MAC case checks scheduler execution,
physical timing and independent MAC/MAC2 masks; its numerical qualification is
separate because the standard fixture's MCS reference mismatch predates replay.
Missing vector payloads or a CUDA GPU skip this optional integration test (77).
"""

__all__: list[str] = ["gpu_present", "verify_full_run", "main"]

import argparse
import ctypes
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

SKIPPED: int = 77
DEFAULT_VECTORS: dict[str, str] = {
    "PDSCH": "testVectors/TVnr_DLMIX_9905_PDSCH_gNB_CUPHY_s0p5.h5",
    "PDCCH": "testVectors/TVnr_DLMIX_9696_PDCCH_gNB_CUPHY_s0p1.h5",
    "CSIRS": "testVectors/TVnr_DLMIX_10047_CSIRS_gNB_CUPHY_s0p2.h5",
    "SSB": "testVectors/TVnr_DLMIX_9481_SSB_gNB_CUPHY_s0p1.h5",
    "MAC": "cuMAC/testVectors/4T4R_type0Alloc/TV_cumac_F08-MC-CC-8PC_DL.h5",
}
FLAGS: dict[str, list[str]] = {
    "PDSCH": ["--D"], "PDCCH": ["--Q"], "CSIRS": ["--Q"],
    "SSB": ["--B"], "MAC": ["--T", "--V", "--R"],
}
OWNERS: dict[str, list[str]] = {
    "PDSCH": ["PDSCH"], "PDCCH": ["PDCCH"], "CSIRS": ["PDCCH"],
    "SSB": ["SSB"], "MAC": ["MAC", "MAC2"],
}
RESULT: re.Pattern[str] = re.compile(
    r"Slot #\s+(\d+): average (PDSCH|PDCCH|CSIRS|SSB|MAC2?)\s+"
    r"run time:\s+([-\d.]+) us from ([-\d.]+)"
)


def gpu_present() -> bool:
    try:
        driver = ctypes.CDLL("libcuda.so.1")
        count = ctypes.c_int()
        return driver.cuInit(0) == 0 and driver.cuDeviceGetCount(ctypes.byref(count)) == 0 and count.value > 0
    except OSError:
        return False


def verify_full_run(output: str, case: str, positions: list[dict[str, list[int]]]) -> None:
    if re.search(r"(?:Test FAIL|REFERENCE CHECK[^\n]*FAILED|Failure: CPU and GPU)", output):
        raise AssertionError("The configured reference check failed")
    if re.search(r"(?:CRC Error Count:|LDPC Error Count:)\s*[1-9]\d*", output):
        raise AssertionError("PDSCH reference output contains errors")
    if case == "PDSCH" and "CRC Error Count: 0" not in output:
        raise AssertionError("PDSCH reference checking did not execute")
    if case in ("PDCCH", "CSIRS") and f"{case} REFERENCE CHECK: PASSED" not in output:
        raise AssertionError(f"{case} reference checking did not execute")
    headers = list(re.finditer(r"(?m)^Slot pattern #\s+(\d+)\s*$", output))
    if [int(header.group(1)) for header in headers] != [0, 1]:
        raise AssertionError("Expected results for both independent slot patterns")
    first_starts = {}
    for index, header in enumerate(headers):
        end = headers[index + 1].start() if index + 1 < len(headers) else len(output)
        rows = RESULT.findall(output[header.end():end])
        for channel, slots in positions[index].items():
            selected = [(int(slot), float(time), float(start))
                        for slot, label, time, start in rows if label == channel]
            if [slot for slot, _, _ in selected] != slots:
                raise AssertionError(f"Pattern {index} {channel}: expected slots {slots}, got {selected}")
            if any(time <= 0 or start < 0 for _, time, start in selected):
                raise AssertionError(f"Pattern {index} {channel} did not execute fresh GPU work")
            if index == 0:
                first_starts[channel] = selected
            else:
                # Coupled workers have separate timer origins and channel delays.
                # Require the moved work to advance by its slot displacement,
                # allowing one slot for variation between those timer origins.
                previous = first_starts[channel]
                if any(start - old_start < (slot - old_slot) * 500 - 550
                       for (slot, _, start), (old_slot, _, old_start) in zip(selected, previous)):
                    raise AssertionError(f"Pattern {index} {channel} did not move with its physical slot")
            if channel in ("MAC", "MAC2"):
                if any(time <= start for _, time, start in selected):
                    raise AssertionError(f"Pattern {index} {channel} has no scheduler duration")
                if any(start < slot * 500 - 50 for slot, _, start in selected):
                    raise AssertionError(f"Pattern {index} {channel} ran before its physical slot")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("repo_root", type=Path)
    parser.add_argument("--case", choices=DEFAULT_VECTORS, required=True)
    args = parser.parse_args()
    binary = args.binary.resolve()
    repo = args.repo_root.resolve()
    vector = Path(os.environ.get(f"ACAR_SLOT_TEST_{args.case}", str(repo / DEFAULT_VECTORS[args.case]))).resolve()
    anchor = Path(os.environ.get("ACAR_SLOT_TEST_PDSCH", str(repo / DEFAULT_VECTORS["PDSCH"]))).resolve()
    anchored = args.case in ("PDCCH", "CSIRS", "SSB")
    for required in ([vector, anchor] if anchored else [vector]):
        if not required.is_file() or required.stat().st_size <= 1024:
            print(f"SKIP: required TV payload is unavailable: {required}")
            return SKIPPED
    if not gpu_present():
        print("SKIP: a CUDA GPU is required")
        return SKIPPED

    positions = ([{"MAC": [0], "MAC2": [2]}, {"MAC": [3], "MAC2": [7]}]
                 if args.case == "MAC" else [{args.case: [0]}, {args.case: [6]}])
    slots = []
    for pattern in positions:
        slots.extend({channel: [str(vector)] for channel, enabled in pattern.items() if slot in enabled}
                     for slot in range(10))
    # A PDSCH owner supplies the physical 500-us clock to the coupled DL workers.
    # Checking phase as well as labels prevents a reporting-only change from passing.
    if anchored:
        for slot in slots:
            slot["PDSCH"] = [str(anchor)]
    config = {"cells": 8 if args.case == "MAC" else 1, "slots_per_pattern": 10, "slots": slots,
              "green_context_sm_alloc": {owner: [0, 16] for owner in OWNERS[args.case]}}
    if anchored:
        config["green_context_sm_alloc"]["PDSCH"] = [0, 16]
    if args.case == "MAC":
        config["cumac_options"] = {"half_precision": 0, "sch_alg": 1,
                                   "modules_called": [1, 1, 1, 1],
                                   "cumac_light_weight_flag": [0] * 10,
                                   "perc_sm_num_thrd_blk": [100.0] * 10}
    cpu = min(os.sched_getaffinity(0))
    with tempfile.TemporaryDirectory(prefix="cubb-slot-pattern-") as directory:
        work = Path(directory)
        vectors = work / "patterns.yaml"
        vectors.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        for mode in (0, 1):
            base = [str(binary), "-n", "-i", str(vectors), "-u", "5", "-r", "2", "-w", "0",
                    "-m", str(mode), "-c", str(cpu), *FLAGS[args.case]]
            if anchored:
                base.append("--D")
            if args.case != "MAC":
                base.extend(["--c", args.case])
            for level in (2, 0, 1):
                command = [*base, "--setup-level", str(level)]
                result = subprocess.run(command, cwd=work, text=True, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, timeout=90)
                try:
                    if level == 2:
                        if result.returncode != 0:
                            raise AssertionError(f"Full setup exited {result.returncode}")
                        verify_full_run(result.stdout, args.case, positions)
                    elif result.returncode == 0 or "homogeneous per-slot pattern layouts" not in result.stdout:
                        raise AssertionError(f"Setup level {level} must reject moved slots")
                except AssertionError:
                    print("Command:", " ".join(command))
                    print(result.stdout)
                    raise
                print(f"PASS: {args.case} mode={mode} level={level} "
                      f"{'current pattern slots' if level == 2 else 'layout rejected'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
