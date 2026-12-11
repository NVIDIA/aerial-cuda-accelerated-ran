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

"""SyncE server: send G.8264 ESMC quality messages on every fronthaul NIC.

The board DPLL clocks all three CX8s from one reference, so every port already
transmits the same frequency. Only NIC0 has a SyncE controller, so synced cannot
run on NIC1/NIC2; this daemon sends the ESMC PDUs from the host instead. It never
tracks a peer and never writes a clock.

QL out (network option 1; SSM QL / enhanced SSM code of the extended QL TLV):
  PRC / PRTC (0x20)   board DPLL runs the LLS-C1 server profile (PLLB priority
                      0xaa = IN3_N GNSS, N mask 0x07, IntSync route 0x4f) with
                      PLLB and PLLC locked continuously for --hold-s seconds (first
                      lock since boot) or --wtr-s seconds (any lock after a loss or
                      a daemon restart within the boot:
                      the G.781 wait-to-restore, so a relock that walks off and
                      loses lock again does not flap the QL)
  EEC1 or DNU / 0xff  anything else: holdover, free-run, another profile, or the
                      DPLL unreadable for longer than STALE_S
Downgrades are immediate; each QL change is sent at once as an event PDU. The QL
being sent is kept in /run/lls-c1-esmc.state for status.sh.

Examples:
  sudo esmc_server.py --iface "aerial00 eno3np0 eno11np0"   (run by lls-c1-esmc.service)
  sudo esmc_server.py --status                              (instantaneous DPLL verdict)
"""
import argparse
import ctypes
import errno
import fcntl
import os
import signal
import socket
import struct
import sys
import time
from typing import Callable, Optional

I2C_BUS, I2C_ADDR = 1, 0x69
LOCK_FILE = "/run/dpll-i2c.lock"
STALE_S = 5
# Last PLLB status change, for status.sh: "pllb=0x44 since=<unix s> origin=...".
# ptp_clock_class.py writes it instead while lls-c1-esmc is not active.
PLLB_STATE = "/run/lls-c1-pllb.state"
# QL currently sent: "ql=PRC since=<unix s> need_s=<hold or wtr>".
QL_STATE = "/run/lls-c1-esmc.state"

SSM = {"PRC": 0x2, "EEC1": 0xB, "DNU": 0xF}
ESSM_PRTC, ESSM_NONE = 0x20, 0xFF

ESMC_DST = bytes.fromhex("0180c2000002")
SLOW_PROTO = 0x8809


class _SmbusData(ctypes.Union):
    _fields_ = [("byte", ctypes.c_uint8), ("block", ctypes.c_uint8 * 34)]


class _SmbusIoctl(ctypes.Structure):
    _fields_ = [("read_write", ctypes.c_uint8), ("command", ctypes.c_uint8),
                ("size", ctypes.c_uint32), ("data", ctypes.POINTER(_SmbusData))]


class Dpll:
    """Read-only SiT95316 access, serialised with the shell scripts via LOCK_FILE."""

    I2C_SLAVE, I2C_SMBUS, BYTE_DATA = 0x0703, 0x0720, 2

    def __init__(self):
        self.fd = None
        self.pllb = None

    def _open(self):
        """Open the bus on first use and after an error (i2c-dev may load after boot)."""
        if self.fd is None:
            fd = os.open(f"/dev/i2c-{I2C_BUS}", os.O_RDWR)
            try:
                fcntl.ioctl(fd, self.I2C_SLAVE, I2C_ADDR)
            except OSError:
                os.close(fd)
                raise
            self.fd = fd

    def _close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None

    def _xfer(self, read, cmd, val=0):
        data = _SmbusData()
        data.byte = val
        req = _SmbusIoctl(1 if read else 0, cmd, self.BYTE_DATA, ctypes.pointer(data))
        fcntl.ioctl(self.fd, self.I2C_SMBUS, req)
        return data.byte

    def rd(self, page, reg):
        self._xfer(False, 0xFF, page)
        return self._xfer(True, reg)

    def server_profile_locked(self) -> Optional[bool]:
        """True/False from one locked read; None if the lock or the bus is unavailable."""
        try:
            lk = os.open(LOCK_FILE, os.O_RDWR | os.O_CREAT, 0o644)
        except OSError:
            return None
        try:
            deadline = time.monotonic() + 2
            while True:
                try:
                    fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() > deadline:
                        return None
                    time.sleep(0.1)
            try:
                self._open()
            except OSError:
                return None
            try:
                prio = [self.rd(0x01, r) for r in range(0x1C, 0x22)]
                f2 = self.rd(0x02, 0xF2)
                route = self.rd(0x00, 0x40)
                pllb = self.rd(0x0B, 0x06)
                pllc = self.rd(0x0C, 0x06)
                self.pllb = pllb
            except OSError:
                self._close()
                return None
            finally:
                if self.fd is not None:
                    try:
                        self._xfer(False, 0xFF, 0x00)
                    except OSError:
                        self._close()
            return (prio == [0xAA] * 6 and f2 == 0x07 and route == 0x4F
                    and pllb == 0x44 and pllc == 0x44)
        finally:
            os.close(lk)


def write_state(path, text) -> bool:
    try:
        tmp = f"{path}.{os.getpid()}.tmp"     # PLLB_STATE has two possible writers
        with open(tmp, "w") as f:
            f.write(text + "\n")
        os.replace(tmp, path)
        return True
    except OSError as e:
        log(f"cannot write {path}: {e.strerror}")
        return False


def read_pllb_state() -> Optional[int]:
    try:
        with open(PLLB_STATE) as f:
            return int(dict(kv.split("=", 1) for kv in f.read().split())["pllb"], 16)
    except (OSError, KeyError, ValueError):
        return None


def write_pllb_state(pllb, origin) -> bool:
    return write_state(PLLB_STATE, f"pllb=0x{pllb:02x} since={time.time():.0f} origin={origin}")


def mac_of(ifc):
    with open(f"/sys/class/net/{ifc}/address") as f:
        return bytes.fromhex(f.read().strip().replace(":", ""))


def esmc_pdu(src, ssm, essm, clock_id, event):
    pdu = struct.pack("!B3sHB3x", 0x0A, bytes.fromhex("0019a7"), 0x0001,
                      0x10 | (0x08 if event else 0))
    pdu += struct.pack("!BHB", 0x01, 4, ssm)
    pdu += struct.pack("!BHB8sBBB5x", 0x02, 20, essm, clock_id, 0, 0, 0)
    return (ESMC_DST + src + struct.pack("!H", SLOW_PROTO) + pdu).ljust(60, b"\0")


class Port:
    def __init__(self, ifc):
        self.ifc, self.sock, self.err, self.sent = ifc, None, None, 0

    def send(self, frame_for: Callable[[bytes], bytes]) -> None:
        try:
            if self.sock is None:
                self.sock = socket.socket(socket.AF_PACKET, socket.SOCK_RAW)
                self.sock.bind((self.ifc, 0))
            self.sock.send(frame_for(mac_of(self.ifc)))
            self.sent += 1
            if self.err is not None:
                log(f"{self.ifc}: sending again")
                self.err = None
        except OSError as e:
            if self.sock is not None and e.errno not in (errno.ENETDOWN, errno.ENOBUFS):
                self.sock.close()
                self.sock = None
            if e.errno != self.err:
                log(f"{self.ifc}: send failed ({e.strerror}); retrying every interval")
                self.err = e.errno


def log(msg):
    print(msg, flush=True)


def main():
    desc, _, examples = __doc__.partition("\nExamples:\n")
    ap = argparse.ArgumentParser(usage="sudo %(prog)s [options]", description=desc,
                                 epilog="Examples:\n" + examples, add_help=False,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    o = ap.add_argument_group("Options")
    o.add_argument("--iface", action="append", default=[], metavar="IFLIST",
                   help="fronthaul interface(s); repeatable, comma/space separated")
    o.add_argument("--clock-id-iface", metavar="IFACE",
                   help="interface whose MAC gives the EUI-64 clock identity (default: first)")
    o.add_argument("--interval", type=float, default=1.0, metavar="SEC",
                   help="seconds between PDUs, 0.1..1 (G.8264: 1 PDU/s; receivers "
                        "declare QL-FAILED after 5 s without one)")
    o.add_argument("--hold-s", type=float, default=10.0, metavar="SEC",
                   help="seconds of continuous lock before advertising PRC, first lock "
                        "since boot (default 10)")
    o.add_argument("--wtr-s", type=float, default=300.0, metavar="SEC",
                   help="wait-to-restore: seconds of continuous lock before PRC after a "
                        "loss or a daemon restart (default 300)")
    o.add_argument("--ql-unlocked", choices=("EEC1", "DNU"), default="EEC1",
                   help="QL sent when not locked (default EEC1)")
    o.add_argument("--status", action="store_true",
                   help="print the instantaneous DPLL verdict and the QL it qualifies for, "
                        "then exit (the QL being sent, after hold and wait-to-restore, "
                        "is in /run/lls-c1-esmc.state)")
    o.add_argument("-h", "--help", action="help", help="show this help")
    a = ap.parse_args()

    dpll = Dpll()
    if a.status:
        v = dpll.server_profile_locked()
        ql = "PRC" if v else a.ql_unlocked
        print(f"dpll_server_profile_locked={'unknown' if v is None else v} ql={ql}")
        return 0

    ifaces = []
    for item in a.iface:
        for i in item.replace(",", " ").split():
            if i not in ifaces:
                ifaces.append(i)
    if not ifaces or not 0.1 <= a.interval <= 1:
        ap.error("need --iface and an --interval in 0.1..1 s")
    m = mac_of(a.clock_id_iface or ifaces[0])
    clock_id = m[:3] + b"\xff\xfe" + m[3:]
    ports = [Port(i) for i in ifaces]

    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    signal.signal(signal.SIGINT, lambda *_: stop.append(1))

    ql, locked_since, last_ok, last_report = None, None, 0.0, 0.0
    ql_published, ql_since, ql_need = None, 0.0, 0.0
    ever_prc = False
    # restoring: the next lock needs --wtr-s. Set after a loss, and at a restart
    # within this boot (QL_STATE survives in /run): a setup re-run reprograms
    # the DPLL, so its first lock is a relock.
    restoring = os.path.exists(QL_STATE)
    pllb_seen = read_pllb_state()                    # kept if PLLB is unchanged
    log(f"ESMC server on {' '.join(ifaces)} clock_id={clock_id.hex()} "
        f"interval={a.interval}s hold={a.hold_s}s wtr={a.wtr_s}s unlocked_ql={a.ql_unlocked}"
        f"{' (restart: first lock needs wtr)' if restoring else ''}")
    while not stop:
        now = time.monotonic()
        v = dpll.server_profile_locked()
        # The locked read can block for up to 2 s; judge the verdict at read time.
        t = time.monotonic()
        if v is not None:
            last_ok = t
            # A failed write leaves pllb_seen, so the next read retries it.
            if dpll.pllb != pllb_seen and write_pllb_state(
                    dpll.pllb, "esmc-start" if pllb_seen is None else "transition"):
                pllb_seen = dpll.pllb
        if v:
            locked_since = locked_since or t
        elif v is False or t - last_ok > STALE_S:
            locked_since = None
        if locked_since is None:
            restoring = restoring or ever_prc
        need = a.wtr_s if restoring else a.hold_s
        want = "PRC" if locked_since and t - locked_since >= need else a.ql_unlocked
        if want == "PRC":
            ever_prc, restoring = True, False
        event = want != ql
        if event:
            log(f"QL {ql or '-'} -> {want} (dpll_server_profile_locked="
                f"{'unknown' if v is None else v}, required lock {need:.0f} s)")
            ql, ql_since, ql_need = want, time.time(), need
        # A failed write leaves ql_published, so the next loop retries it.
        if ql != ql_published and write_state(
                QL_STATE, f"ql={ql} since={ql_since:.0f} need_s={ql_need:.0f}"):
            ql_published = ql
        essm = ESSM_PRTC if ql == "PRC" else ESSM_NONE
        for p in ports:
            p.send(lambda src: esmc_pdu(src, SSM[ql], essm, clock_id, event))
        if now - last_report >= 60:
            log(f"QL={ql} sent: " + " ".join(f"{p.ifc}={p.sent}" for p in ports))
            last_report = now
        time.sleep(max(0.0, a.interval - (time.monotonic() - now)))
    log("stopped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
