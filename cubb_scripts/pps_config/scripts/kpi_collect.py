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

"""usage: sudo kpi_collect.py IFACE SECONDS OUT.csv

Read-only 1 Hz timing KPI sampler for one LLS-C1 node. Normally run by
kpi_test.sh; summarize the CSV with kpi_report.py.

Arguments:
  IFACE        primary NIC (its PHC is compared with CLOCK_REALTIME)
  SECONDS      sampling window, whole seconds > 0
  OUT.csv      output CSV

Options:
  -h, --help   show this help

Columns:
  mono, utc        sample time (CLOCK_MONOTONIC, CLOCK_REALTIME)
  sys_phc_ns       CLOCK_REALTIME - primary NIC PHC, whole seconds removed
                   (PTP_SYS_OFFSET_EXTENDED, best of 10 reads; empty if it fails)
  gp52_ns          fraction of the GP52 1PPS assert timestamp, signed: system
                   time at the hardware 1PPS edge (server: GNSS via DPLL;
                   client: NIC PHC 1PPS via DPLL). Empty when no new edge or
                   no th500-gp52 PPS device.
Samples stay on a 1 s grid; a slow sample skips the missed slots (gap in mono).
  gp72_skipped, gp72_err, gp52_events   driver counters
  ptp_off_ns       ptp4l master_offset (client), from pmc
  chrony_off_ns, chrony_freq_ppm        chronyc tracking (when chrony runs)
"""
import fcntl, math, os, struct, subprocess, sys, time

if "-h" in sys.argv[1:] or "--help" in sys.argv[1:]:
    print(__doc__.strip())
    sys.exit(0)
if len(sys.argv) != 4 or not (sys.argv[2].isascii() and sys.argv[2].isdigit()) \
        or int(sys.argv[2]) <= 0:
    print(__doc__.split("\n\n", 1)[0], file=sys.stderr)
    sys.exit(2)
iface, dur, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
phc = next((ln.split(":")[1].strip() for ln in
            subprocess.run(["ethtool", "-T", iface], capture_output=True,
                           text=True).stdout.splitlines()
            if "PTP Hardware Clock" in ln), None)
if phc is None or not phc.isdigit():
    sys.exit(f"{iface}: no PTP hardware clock")
fd = os.open(f"/dev/ptp{phc}", os.O_RDWR)
N = 10
SIZE = 16 + 25 * 3 * 16                      # struct holds PTP_MAX_SAMPLES=25
REQ = (3 << 30) | (SIZE << 16) | (ord('=') << 8) | 9
P = "/sys/module/th500_gp52_gp72_pps/parameters"


def rd(path: str) -> str:
    try:
        return open(path).read().strip()
    except OSError:
        return ""


try:
    pps = next((d for d in os.listdir("/sys/class/pps")
                if rd(f"/sys/class/pps/{d}/name") == "th500-gp52"), None)
except OSError:
    pps = None


def sys_phc() -> "int | str":
    buf = bytearray(SIZE)
    struct.pack_into('I', buf, 0, N)
    try:
        fcntl.ioctl(fd, REQ, buf)
    except OSError:
        return ""
    best = None
    for i in range(N):
        s0, n0, _, sp, np_, _, s1, n1, _ = struct.unpack_from('qIIqIIqII', buf, 16 + i * 48)
        t0, tp, t1 = s0 * 10**9 + n0, sp * 10**9 + np_, s1 * 10**9 + n1
        if best is None or t1 - t0 < best[0]:
            best = (t1 - t0, (t0 + t1) // 2 - tp)
    d = best[1]
    return d - round(d / 1e9) * 10**9


def run(cmd: "list[str]") -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=2).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


chrony = subprocess.run(["systemctl", "is-active", "--quiet", "chrony"]).returncode == 0
last_seq = None
with open(out, "w") as f:
    f.write("mono,utc,sys_phc_ns,gp52_ns,gp72_skipped,gp72_err,gp52_events,"
            "ptp_off_ns,chrony_off_ns,chrony_freq_ppm\n")
    t_end = time.monotonic() + dur
    nxt = time.monotonic()
    while time.monotonic() < t_end:
        a = rd(f"/sys/class/pps/{pps}/assert") if pps else ""   # "sec.nsec#seq"
        gp52 = ""
        if "#" in a:
            ts, seq = a.split("#")
            if seq != last_seq and last_seq is not None:
                ns = int(ts.split(".")[1])
                gp52 = str(ns - 10**9 if ns > 5 * 10**8 else ns)
            last_seq = seq
        po = ""
        for ln in run(["pmc", "-u", "-b", "0", "-d", "24", "GET TIME_STATUS_NP"]).splitlines():
            if "master_offset" in ln:
                po = ln.split()[1]
        co = cf = ""
        if chrony:
            for ln in run(["chronyc", "-c", "tracking"]).splitlines():
                v = ln.split(",")
                if len(v) > 7:                              # 5 = last offset (s), 7 = freq (ppm)
                    co = str(int(float(v[5]) * 1e9))
                    cf = v[7]
        f.write(f"{time.monotonic():.3f},{time.time():.3f},{sys_phc()},{gp52},"
                f"{rd(P + '/output_skipped')},{rd(P + '/output_last_error')},"
                f"{rd(P + '/events')},{po},{co},{cf}\n")
        f.flush()
        nxt += 1.0
        now = time.monotonic()
        if nxt < now:                                   # slow sample: skip missed slots, no burst
            nxt += math.ceil(now - nxt)
        time.sleep(nxt - now)
