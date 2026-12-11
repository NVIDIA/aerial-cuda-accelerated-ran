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

"""NMEA relay for GNSS-loss tests (ts2phc_holdover_test.sh).

Reads the GNSS receiver's serial port and re-emits its sentences on a
pseudo-terminal, symlinked at --link, that ts2phc opens instead of the receiver.
The mode is re-read from --mode-file before every sentence:

  pass    forward every sentence unchanged
  nofix   forward, but RMC status A -> V (receiver without a fix)
  silent  forward nothing (receiver or cable gone)

The relay owns the receiver port while it runs; stop ts2phc first.
"""

import argparse
import fcntl
import os
import pty
import signal
import struct
import sys
import termios
import tty

MODES = ("pass", "nofix", "silent")


def checksum(body: bytes) -> bytes:
    c = 0
    for b in body:
        c ^= b
    return b"%02X" % c


def no_fix(line: bytes) -> bytes:
    """Return an RMC sentence with status V and a recomputed checksum."""
    if not (line.startswith(b"$G") and line[3:6] == b"RMC"):
        return line
    star = line.find(b"*")
    if star < 0:
        return line
    fields = line[1:star].split(b",")
    if len(fields) < 3:
        return line
    fields[2] = b"V"
    body = b",".join(fields)
    return b"$" + body + b"*" + checksum(body) + b"\r\n"


def read_mode(path: str, last: str) -> str:
    try:
        with open(path) as f:
            m = f.read().strip()
    except OSError:
        return last
    return m if m in MODES else last


def main() -> int:
    ap = argparse.ArgumentParser(usage="sudo %(prog)s [options]", description=__doc__,
                                 add_help=False,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    o = ap.add_argument_group("Options")
    o.add_argument("--tty", default="/dev/ttyACM0",
                   help="GNSS receiver serial port (default /dev/ttyACM0)")
    o.add_argument("--link", default="/run/lls-c1-nmea-relay",
                   help="pty symlink for ts2phc (default /run/lls-c1-nmea-relay)")
    o.add_argument("--mode-file", metavar="FILE", default="/run/lls-c1-nmea-relay.mode",
                   help="mode file: pass, nofix or silent (default /run/lls-c1-nmea-relay.mode)")
    o.add_argument("-h", "--help", action="help", help="show this help")
    a = ap.parse_args()

    src = os.open(a.tty, os.O_RDONLY | os.O_NOCTTY)
    tty.setraw(src)
    attr = termios.tcgetattr(src)
    attr[4] = attr[5] = termios.B9600
    termios.tcsetattr(src, termios.TCSANOW, attr)

    master, slave = pty.openpty()
    tty.setraw(slave)
    os.set_blocking(master, False)
    name = os.ttyname(slave)
    try:
        os.unlink(a.link)
    except FileNotFoundError:
        pass
    os.symlink(name, a.link)

    def unlink() -> None:
        try:
            if os.path.realpath(a.link) == name:
                os.unlink(a.link)
        except OSError:
            pass

    def stop(*_: object) -> None:
        unlink()
        sys.exit(0)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    print(f"nmea relay: {a.tty} -> {name} ({a.link}), mode file {a.mode_file}", flush=True)

    mode, buf = "pass", b""
    while True:
        try:
            chunk = os.read(src, 512)
        except OSError as e:
            print(f"nmea relay: {a.tty}: {e.strerror}", flush=True)
            unlink()
            return 1
        if not chunk:
            stop()
        buf += chunk
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            line = line.rstrip(b"\r") + b"\r\n"
            m = read_mode(a.mode_file, mode)
            if m != mode:
                print(f"nmea relay: mode {mode} -> {m}", flush=True)
                mode = m
            if mode == "silent":
                continue
            if mode == "nofix":
                line = no_fix(line)
            # A sentence read late is stamped with the wrong local time, so drop
            # any backlog older than about one second instead of delivering it.
            unread = struct.unpack("i", fcntl.ioctl(slave, termios.FIONREAD, b"\0\0\0\0"))[0]
            if unread > 1024:
                termios.tcflush(slave, termios.TCIFLUSH)
            try:
                n = os.write(master, line)
            except BlockingIOError:
                n = 0
            # A partial sentence would merge with the next one; drop it.
            if 0 < n < len(line):
                termios.tcflush(slave, termios.TCIFLUSH)


if __name__ == "__main__":
    sys.exit(main())
