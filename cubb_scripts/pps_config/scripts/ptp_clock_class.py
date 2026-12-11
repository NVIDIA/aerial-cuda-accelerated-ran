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

"""PTP server: advertise the GNSS state as the G.8275.1 T-GM clockClass.

Reads the board DPLL once a second (the same verdict as esmc_server.py) and sets
ptp4l's GRANDMASTER_SETTINGS_NP through pmc, so every PTP client sees GNSS loss
and recovery in the Announce messages:

  state        when                                        class  accuracy  traceable  timeSource
  locked       LLS-C1 server profile locked for --hold-s   6      0x21      time+freq  0x20 GNSS
               (first lock since boot) or --wtr-s (after a loss or a restart)
  holdover     locked before, now not, < --holdover-s ago  7      0xfe      time+freq  0xa0 internal osc
  out-of-spec  holdover for --holdover-s or longer         160    0xfe      no         0xa0
  free-run     never locked since start                    248    0xfe      no         0xa0

ptp4l starts from its config (clockClass 248); ptp4l is re-read on every state
change and every 10 s, so a ptp4l restart is re-applied within about 10 s.
Writes no clock. While lls-c1-esmc is not active it keeps /run/lls-c1-pllb.state
(last PLLB status change, for status.sh) the way esmc_server.py does.

Examples:
  sudo ptp_clock_class.py [--domain 24]        (run by lls-c1-clockclass.service)
  sudo ptp_clock_class.py --status             (print the class that would be set)
"""
import argparse
import os
import signal
import subprocess
import sys
import time
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from esmc_server import Dpll, read_pllb_state, write_pllb_state, write_state  # noqa: E402

STALE_S = 5
# Current state: "state=locked class=6 since=<unix s>". Kept in /run, so its
# presence at start means a restart within this boot.
CC_STATE = "/run/lls-c1-clockclass.state"
CLASS = {  # state: (clockClass, clockAccuracy, offsetScaledLogVariance, timeTraceable,
           #         frequencyTraceable, timeSource)
    "locked": (6, 0x21, 0x4E5D, 1, 1, 0x20),
    "holdover": (7, 0xFE, 0xFFFF, 1, 1, 0xA0),
    "out-of-spec": (160, 0xFE, 0xFFFF, 0, 0, 0xA0),
    "free-run": (248, 0xFE, 0xFFFF, 0, 0, 0xA0),
}
RESPONSE = "RESPONSE MANAGEMENT GRANDMASTER_SETTINGS_NP"
GM_KEYS = ("clockClass", "clockAccuracy", "offsetScaledLogVariance", "currentUtcOffset",
           "leap61", "leap59", "currentUtcOffsetValid", "ptpTimescale",
           "timeTraceable", "frequencyTraceable", "timeSource")


def log(msg: str) -> None:
    print(msg, flush=True)


def pmc(domain: int, cmd: str) -> str:
    r = subprocess.run(["pmc", "-u", "-b", "0", "-d", str(domain), cmd],
                       capture_output=True, text=True, timeout=5)
    return r.stdout


def gm_get(domain: int) -> Optional[dict]:
    """Current GRANDMASTER_SETTINGS_NP as {key: int}, or None when ptp4l does not answer."""
    out = pmc(domain, "GET GRANDMASTER_SETTINGS_NP")
    if RESPONSE not in out:
        return None
    gm = {}
    for line in out.splitlines():
        p = line.split()
        if len(p) == 2 and p[0] in GM_KEYS:
            try:
                gm[p[0]] = int(p[1], 0)
            except ValueError:
                return None
    return gm if len(gm) == len(GM_KEYS) else None


def esmc_active() -> bool:
    try:
        return subprocess.run(["systemctl", "is-active", "--quiet", "lls-c1-esmc"],
                              timeout=5).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def gm_set(domain: int, gm: dict) -> bool:
    cmd = "SET GRANDMASTER_SETTINGS_NP " + " ".join(
        f"{k} 0x{gm[k]:x}" if k in ("clockAccuracy", "offsetScaledLogVariance", "timeSource")
        else f"{k} {gm[k]}" for k in GM_KEYS)
    return RESPONSE in pmc(domain, cmd)


def want_settings(gm: dict, state: str) -> dict:
    c, acc, var, tt, ft, ts = CLASS[state]
    w = dict(gm, clockClass=c, clockAccuracy=acc, offsetScaledLogVariance=var,
             timeTraceable=tt, frequencyTraceable=ft, timeSource=ts)
    # GNSS gives UTC-TAI; keep the configured offset but mark it valid only while traceable.
    w["currentUtcOffsetValid"] = tt
    return w


class Verdict:
    """locked / holdover / out-of-spec / free-run from successive DPLL reads."""

    def __init__(self, hold_s: float, holdover_s: float, wtr_s: float) -> None:
        self.hold_s, self.holdover_s, self.wtr_s = hold_s, holdover_s, wtr_s
        self.locked_since = None
        self.lost_at = None
        self.ever_locked = False
        self.restoring = False   # lost after a lock: the next lock needs wtr_s
        self.last_ok = 0.0

    def update(self, v: Optional[bool], t: float) -> str:
        if v is not None:
            self.last_ok = t
        if v:
            self.locked_since = self.locked_since or t
        elif v is False or t - self.last_ok > STALE_S:
            self.locked_since = None
            self.restoring = self.restoring or self.ever_locked
        need = self.wtr_s if self.restoring else self.hold_s
        if self.locked_since and t - self.locked_since >= need:
            self.ever_locked, self.lost_at, self.restoring = True, None, False
            return "locked"
        if not self.ever_locked:
            return "free-run"
        self.lost_at = self.lost_at or t
        return "holdover" if t - self.lost_at < self.holdover_s else "out-of-spec"


def main() -> int:
    desc, _, examples = __doc__.partition("\nExamples:\n")
    ap = argparse.ArgumentParser(usage="sudo %(prog)s [options]", description=desc,
                                 epilog="Examples:\n" + examples, add_help=False,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    o = ap.add_argument_group("Options")
    o.add_argument("--domain", type=int, default=24, metavar="N",
                   help="PTP domain of ptp4l (default 24)")
    o.add_argument("--interval", type=float, default=1.0, metavar="SEC",
                   help="seconds between DPLL reads, 0.1..10 (default 1)")
    o.add_argument("--hold-s", type=float, default=10.0, metavar="SEC",
                   help="seconds of continuous lock before advertising class 6, first lock "
                        "since boot (default 10)")
    o.add_argument("--wtr-s", type=float, default=300.0, metavar="SEC",
                   help="wait-to-restore: seconds of continuous lock before class 6 after a "
                        "loss or a daemon restart (default 300)")
    o.add_argument("--holdover-s", type=float, default=3600.0, metavar="SEC",
                   help="seconds of holdover advertised as in spec, class 7 (default 3600)")
    o.add_argument("--status", action="store_true",
                   help="print the DPLL verdict and ptp4l's current class, then exit")
    o.add_argument("-h", "--help", action="help", help="show this help")
    a = ap.parse_args()

    dpll = Dpll()
    if a.status:
        v = dpll.server_profile_locked()
        try:
            gm = gm_get(a.domain)
            cur = "no-ptp4l" if gm is None else gm["clockClass"]
        except (OSError, subprocess.TimeoutExpired):
            cur = "pmc-failed"
        print(f"dpll_server_profile_locked={'unknown' if v is None else v} "
              f"ptp4l_clockClass={cur}")
        return 0
    if not 0.1 <= a.interval <= 10:
        ap.error("--interval must be in 0.1..10 s")

    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    signal.signal(signal.SIGINT, lambda *_: stop.append(1))
    verdict = Verdict(a.hold_s, a.holdover_s, a.wtr_s)
    # A restart within this boot (setup re-run reprograms the DPLL) is a relock:
    # its first lock needs --wtr-s.
    verdict.restoring = os.path.exists(CC_STATE)
    state, applied, last_check, ptp_err = None, None, 0.0, None
    pllb_seen = read_pllb_state()
    log(f"clockClass server domain={a.domain} hold={a.hold_s}s wtr={a.wtr_s}s "
        f"holdover={a.holdover_s}s{' (restart: first lock needs wtr)' if verdict.restoring else ''}")
    while not stop:
        now = time.monotonic()
        v = dpll.server_profile_locked()
        if v is not None and dpll.pllb != pllb_seen:
            if not esmc_active():
                if write_pllb_state(dpll.pllb,
                                    "clockclass-start" if pllb_seen is None else "transition"):
                    pllb_seen = dpll.pllb
            else:
                # ESMC publishes; track the file so a value it never wrote is
                # published here once it stops.
                pllb_seen = read_pllb_state()
        new = verdict.update(v, time.monotonic())
        if new != state:
            log(f"state {state or '-'} -> {new} (clockClass {CLASS[new][0]})")
            state = new
            write_state(CC_STATE, f"state={state} class={CLASS[state][0]} since={time.time():.0f}")
        # Re-read ptp4l on a state change and every 10 s, to re-apply after a ptp4l restart.
        if state != applied or now - last_check >= 10:
            last_check = now
            err = None
            try:
                gm = gm_get(a.domain)
                if gm is None:
                    err, applied = "ptp4l not answering", None
                else:
                    w = want_settings(gm, state)
                    if gm != w:
                        if gm_set(a.domain, w):
                            log(f"ptp4l clockClass {gm['clockClass']} -> {w['clockClass']}")
                        else:
                            err = "SET GRANDMASTER_SETTINGS_NP refused"
                    applied = state if err is None else None
            except (OSError, subprocess.TimeoutExpired) as e:
                err, applied = f"pmc failed ({e})", None
            if err != ptp_err:
                log(err if err else "ptp4l settings applied")
                ptp_err = err
        time.sleep(max(0.0, a.interval - (time.monotonic() - now)))
    log("stopped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
