#!/bin/bash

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

# Emulate a receiver-side GNSS loss without forcing DPLL holdover, changing
# DPLL registers, stopping ts2phc or changing the serial-port settings.
#
# ts2phc remains the sole /dev/ttyACM0 reader. This script opens a separate
# write-only descriptor long enough to queue one UBX CFG-VALSET frame. The
# degradation preset leaves only BeiDou enabled and raises the minimum
# elevation to 60 degrees. The restore preset enables the normal constellation
# set and restores the minimum elevation to 10 degrees.
#
# The restore preset is guaranteed to be attempted after the degradation frame,
# including on SIGINT/SIGTERM/SIGHUP. The write-only method cannot read the UBX
# ACK; automatic PLLB holdover and re-lock provide end-to-end confirmation.
set -u
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=common.sh
. "$SCRIPT_DIR/common.sh"

BASELINE=120 DEGRADED=120 RECOVER=1200 SLOPE_LIMIT=1
DEVICE=/dev/ttyACM0 OUT=""
usage() {
  cat <<EOF
usage: sudo $0 --gnss-only-verified [options]

Emulate a GNSS receiver loss while ts2phc keeps reading NMEA. No DPLL register,
service or serial-port-setting changes are made.
With a running ts2phc 4.4+, also verify read-only that every PHC stays within
100 ns during holdover and that normal NMEA steering resumes after restore.
Older ts2phc versions print a warning and skip these PHC checks.

Options:
  --baseline SEC   stable PLLB baseline (default $BASELINE)
  --degraded SEC   receiver degradation interval (default $DEGRADED)
  --recover SEC    observation after the restore preset (default $RECOVER)
  --slope-limit N  maximum absolute locked recovery slope in ns/min
                   (default $SLOPE_LIMIT)
  --device DEV     GNSS receiver serial device (default $DEVICE)
  --out FILE       new CSV file (default
                   /var/log/dpll-comparator/gnss_receiver_<timestamp>_<pid>.csv)
  -h, --help       show this help

The required --gnss-only-verified flag acknowledges that the fixed degradation
and restore presets are appropriate for this receiver.
EOF
  exit "${1:-0}"
}
ACK=0
while [ $# -gt 0 ]; do
  case "$1" in
    --gnss-only-verified) ACK=1; shift ;;
    --baseline|--degraded|--recover)
      [ $# -ge 2 ] && [[ $2 =~ ^[1-9][0-9]*$ ]] || { echo "$1 needs positive SECONDS" >&2; exit 2; }
      case "$1" in
        --baseline) BASELINE=$2 ;;
        --degraded) DEGRADED=$2 ;;
        --recover) RECOVER=$2 ;;
      esac
      shift 2 ;;
    --device) [ $# -ge 2 ] || { echo "--device needs DEV" >&2; exit 2; }; DEVICE=$2; shift 2 ;;
    --out) [ $# -ge 2 ] || { echo "--out needs FILE" >&2; exit 2; }; OUT=$2; shift 2 ;;
    --slope-limit)
      [ $# -ge 2 ] && [[ $2 =~ ^[0-9]+([.][0-9]+)?$ ]] ||
        { echo "--slope-limit needs non-negative NS_PER_MIN" >&2; exit 2; }
      SLOPE_LIMIT=$2; shift 2 ;;
    -h|--help) usage 0 ;;
    *) echo "unknown argument: $1" >&2; usage 2 ;;
  esac
done
[ "$ACK" = 1 ] || { echo "--gnss-only-verified is required" >&2; usage 2; }
[ "$(id -u)" = 0 ] || { echo "RESULT=FAIL reason=run-as-root"; exit 2; }
[ -c "$DEVICE" ] || { echo "RESULT=FAIL reason=not-a-character-device device=$DEVICE"; exit 2; }
why=$(pps_sys_writer_ok) || {
  echo "RESULT=FAIL reason=$why (chronyd on GP52 must be the only CLOCK_REALTIME writer)"
  exit 1
}
D=/var/log/dpll-comparator
mkdir -p "$D"
: "${OUT:=$D/gnss_receiver_$(date -u +%Y%m%d_%H%M%S)_$$.csv}"
[ ! -e "$OUT" ] || { echo "RESULT=FAIL reason=output-exists file=$OUT"; exit 2; }

python3 - "$DEVICE" "$OUT" "$BASELINE" "$DEGRADED" "$RECOVER" "$SLOPE_LIMIT" \
  "$SCRIPT_DIR/common.sh" <<'PY'
import csv
import fcntl
import os
import re
import select
import signal
import statistics
import struct
import subprocess
import sys
import termios
import time

device, output = sys.argv[1:3]
baseline_s, degraded_s, recover_s = map(int, sys.argv[3:6])
slope_limit = float(sys.argv[6])
common_script = sys.argv[7]
recovery_settle_s, min_slope_window_s = 300, 600
source = "/var/log/dpll-comparator/samples.csv"
phc_limit_ns = 100
stage_bounds = {}

# UBX CFG-SIGNAL-* plus CFG-NAVSPG-INFIL_MINELEV. The degradation preset
# disables GPS/SBAS/Galileo/QZSS/GLONASS/NavIC, keeps BeiDou, and sets 60 deg.
# Restore enables the normal set (GLONASS remains off) and sets 10 deg.
keys = (
    0x1031001F, 0x10310020, 0x10310021, 0x10310022,
    0x10310024, 0x10310025, 0x10310026, 0x201100A4,
)
degradation = (0, 0, 0, 1, 0, 0, 0, 60)
restore = (1, 1, 1, 1, 1, 0, 1, 10)


def packet(values):
    payload = b"\x00\x01\x00\x00" + b"".join(
        struct.pack("<IB", key, value) for key, value in zip(keys, values)
    )
    body = struct.pack("<BBH", 0x06, 0x8A, len(payload)) + payload
    ck_a = ck_b = 0
    for value in body:
        ck_a = (ck_a + value) & 0xFF
        ck_b = (ck_b + ck_a) & 0xFF
    return b"\xB5\x62" + body + bytes((ck_a, ck_b))


def check_owner():
    result = subprocess.run(
        ["fuser", device], capture_output=True, text=True, timeout=3, check=False
    )
    owners = result.stdout.split()
    if len(owners) != 1:
        raise RuntimeError(f"expected one {device} owner, found {owners}")
    with open(f"/proc/{owners[0]}/comm", encoding="ascii") as stream:
        owner = stream.read().strip()
    if owner != "ts2phc":
        raise RuntimeError(f"expected ts2phc to own {device}, found {owner}")
    return int(owners[0])


def running_ts2phc(pid):
    executable = os.readlink(f"/proc/{pid}/exe")
    result = subprocess.run(
        [executable, "-v"], capture_output=True, text=True, timeout=3, check=False
    )
    version_text = (result.stdout or result.stderr).strip()
    match = re.search(r"(\d+)\.(\d+)", version_text)
    version = 0 if match is None else int(match.group(1)) * 100 + int(match.group(2))
    if version < 404:
        print(
            f"WARNING: running ts2phc {version_text or 'version unknown'} is older "
            "than 4.4; PHC holdover checks are skipped"
        )
        return None

    args = open(f"/proc/{pid}/cmdline", "rb").read().split(b"\0")
    try:
        config = os.fsdecode(args[args.index(b"-f") + 1])
    except (ValueError, IndexError):
        raise RuntimeError("running ts2phc has no -f configuration argument")
    holdover = 0
    interfaces = []
    with open(config, encoding="utf-8") as stream:
        for line in stream:
            words = line.split()
            if words and words[0] == "ts2phc.holdover":
                holdover = int(words[1])
            section = re.fullmatch(r"\s*\[([^]]+)\]\s*", line)
            if section and section.group(1) != "global":
                interfaces.append(section.group(1))
    if holdover < degraded_s:
        raise RuntimeError(
            f"ts2phc.holdover={holdover}s is shorter than degradation={degraded_s}s"
        )
    if not interfaces:
        raise RuntimeError(f"no PHC interfaces in {config}")

    pairs = []
    for interface in interfaces:
        result = subprocess.run(
            ["ethtool", "-T", interface],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        match = re.search(r"PTP Hardware Clock:\s*(\d+)", result.stdout)
        if match is None:
            raise RuntimeError(f"cannot resolve PHC for {interface}")
        pairs.append((interface, int(match.group(1))))

    recent = subprocess.run(
        ["journalctl", "-u", "ts2phc-lls-c1", "--since", "-30s", "-o", "cat",
         "--no-pager"],
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    ).stdout
    latest_states = {}
    state_line = re.compile(r"(/dev/ptp\d+) offset\s+-?\d+ s(\d) ")
    for line in recent.splitlines():
        match = state_line.search(line)
        if match:
            latest_states[match.group(1)] = match.group(2)
    unstable = [
        f"/dev/ptp{phc}"
        for _, phc in pairs
        if latest_states.get(f"/dev/ptp{phc}") != "3"
    ]
    if unstable:
        raise RuntimeError(f"ts2phc baseline is not s3 on {', '.join(unstable)}")

    print(
        f"ts2phc holdover checks enabled: {version_text}, holdover={holdover}s, "
        f"PHCs={' '.join(interface for interface, _ in pairs)}"
    )
    return pairs


PTP_MAX_SAMPLES = 25
PTP_SAMPLES = 10
PTP_STRUCT_SIZE = 16 + PTP_MAX_SAMPLES * 3 * 16
PTP_SYS_OFFSET_EXTENDED = (
    (3 << 30) | (PTP_STRUCT_SIZE << 16) | (ord("=") << 8) | 9
)


def open_phcs(pairs):
    return [(interface, phc, os.open(f"/dev/ptp{phc}", os.O_RDWR))
            for interface, phc in pairs]


def system_minus_phc(fd):
    measurements = []
    for _ in range(3):
        buffer = bytearray(PTP_STRUCT_SIZE)
        struct.pack_into("I", buffer, 0, PTP_SAMPLES)
        fcntl.ioctl(fd, PTP_SYS_OFFSET_EXTENDED, buffer)
        best = None
        for sample in range(PTP_SAMPLES):
            values = struct.unpack_from(
                "qIIqIIqII", buffer, 16 + sample * 48
            )
            system_0 = values[0] * 1_000_000_000 + values[1]
            phc = values[3] * 1_000_000_000 + values[4]
            system_1 = values[6] * 1_000_000_000 + values[7]
            candidate = (
                system_1 - system_0,
                (system_0 + system_1) // 2 - phc,
            )
            if best is None or candidate[0] < best[0]:
                best = candidate
        measurements.append(best[1])
    difference = sorted(measurements)[1]
    return difference - round(difference / 1_000_000_000) * 1_000_000_000


def send(fd, values):
    data = packet(values)
    _, writable, _ = select.select([], [fd], [], 3)
    if not writable or os.write(fd, data) != len(data):
        raise RuntimeError("UBX frame not fully queued")


def latest():
    with open(source, "rb") as stream:
        header = stream.readline().decode().strip()
        stream.seek(max(stream.tell(), os.fstat(stream.fileno()).st_size - 4096))
        for line in reversed(stream.read().decode().splitlines()):
            row = next(csv.DictReader([header, line]))
            try:
                if 0 <= time.time() - float(row["unix"]) <= 5:
                    return row
            except (KeyError, TypeError, ValueError):
                pass
    raise RuntimeError("comparator log missing or stale")


def require_single_system_writer():
    result = subprocess.run(
        [
            "bash", "-c",
            '. "$1"; pps_sys_writer_ok',
            "gnss_receiver_loss_test", common_script,
        ],
        capture_output=True,
        text=True,
        timeout=3,
        check=False,
    )
    if result.returncode:
        reason = (result.stdout or result.stderr).strip() or "system-writer-changed"
        raise RuntimeError(reason)


base_fields = ("utc", "pllb", "hold", "branch", "lock", "phase_ns")
phc_handles = []
fields = base_fields


def stage(name, seconds, writer, stream):
    print(f"{name}: {seconds}s", flush=True)
    wall_start = time.time()
    start = time.monotonic()
    rows = []
    last = None
    while time.monotonic() - start < seconds:
        if interrupted_signal is not None:
            raise SystemExit(128 + interrupted_signal)
        row = latest()
        if row["utc"] != last:
            elapsed = round(time.monotonic() - start, 2)
            if phc_handles:
                require_single_system_writer()
            for interface, _, fd in phc_handles:
                row[f"sys_minus_{interface}_ns"] = system_minus_phc(fd)
            writer.writerow([name, elapsed, *(row[key] for key in fields)])
            stream.flush()
            rows.append((elapsed, row))
            last = row["utc"]
        time.sleep(1)
    stage_bounds[name] = (wall_start, time.time())
    return rows


interrupted_signal = None


def interrupted(signum, _frame):
    global interrupted_signal
    interrupted_signal = signum


signals = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
for sig in signals:
    signal.signal(sig, interrupted)

owner_pid = check_owner()
phc_pairs = running_ts2phc(owner_pid)
if phc_pairs is not None:
    phc_handles = open_phcs(phc_pairs)
    fields = base_fields + tuple(
        f"sys_minus_{interface}_ns" for interface, _ in phc_pairs
    )
journal_start = time.time()
with open(output, "x", newline="", encoding="utf-8") as stream:
    writer = csv.writer(stream)
    writer.writerow(("stage", "stage_s", *fields))
    baseline = stage("baseline", baseline_s, writer, stream)
    baseline_states = [int(row["pllb"], 16) for _, row in baseline]
    if len(baseline_states) < 0.75 * baseline_s or any(
        state != 0x44 for state in baseline_states
    ):
        raise RuntimeError("no stable PLLB baseline; no receiver command sent")

    check_owner()
    fd = os.open(device, os.O_WRONLY | os.O_NOCTTY | os.O_NONBLOCK)
    if termios.tcgetattr(fd)[1] & termios.OPOST:
        os.close(fd)
        raise RuntimeError("TTY output processing is enabled; no receiver command sent")
    try:
        send(fd, degradation)
        degraded = stage("degraded_preset_sent", degraded_s, writer, stream)
    finally:
        # Signal handlers only record the signal, so restoration and descriptor
        # cleanup cannot be interrupted by a second signal.
        try:
            send(fd, restore)
            print("10-degree restore preset queued; receiver ACK not read", flush=True)
        except Exception as exc:
            print(f"RESTORE SEND FAILED: {exc}; operator recovery required", file=sys.stderr)
            raise
        finally:
            os.close(fd)
        if interrupted_signal is not None:
            raise SystemExit(128 + interrupted_signal)

    recovered = stage("restore_preset_sent", recover_s, writer, stream)

ts2phc_ok = True
if phc_pairs is not None:
    problems = []
    print(
        f"ts2phc PHC holdover (limit {phc_limit_ns} ns from baseline mean):"
    )
    for interface, _ in phc_pairs:
        key = f"sys_minus_{interface}_ns"
        baseline_values = [float(row[key]) for _, row in baseline]
        degraded_values = [float(row[key]) for _, row in degraded]
        recovered_values = [float(row[key]) for _, row in recovered]
        if (
            len(baseline_values) < 0.75 * baseline_s
            or len(degraded_values) < 0.75 * degraded_s
            or len(recovered_values) < min(30, 0.75 * recover_s)
        ):
            problems.append(f"{interface}: insufficient PHC samples")
            continue
        baseline_mean = statistics.mean(baseline_values)
        degraded_drift = [value - baseline_mean for value in degraded_values]
        recovery_tail = [
            value - baseline_mean for value in recovered_values[-30:]
        ]
        maximum = max(abs(value) for value in degraded_drift)
        tail_maximum = max(abs(value) for value in recovery_tail)
        print(
            f"  {interface}: baseline {baseline_mean:+.1f} ns; "
            f"degraded max|drift| {maximum:.1f} ns; "
            f"recovery-tail max|drift| {tail_maximum:.1f} ns"
        )
        if maximum > phc_limit_ns:
            problems.append(
                f"{interface}: degraded PHC drift {maximum:.1f} ns"
            )
        if tail_maximum > phc_limit_ns:
            problems.append(
                f"{interface}: recovery-tail PHC drift {tail_maximum:.1f} ns"
            )

    journal_end = time.time()
    journal = subprocess.run(
        [
            "journalctl", "-u", "ts2phc-lls-c1",
            "--since", f"@{journal_start:.3f}",
            "--until", f"@{journal_end:.3f}",
            "-o", "short-unix", "--no-pager",
        ],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    ).stdout
    offset_line = re.compile(
        r"^(\d+\.\d+).*?(/dev/ptp\d+) offset\s+-?\d+ s\d "
        r"freq\s+\S+( holdover)?"
    )
    settled_line = re.compile(
        r"^(\d+\.\d+).*?(/dev/ptp\d+) offset\s+-?\d+ s3 "
        r"freq\s+\S+( holdover)?"
    )
    lost_line = re.compile(
        r"^(\d+\.\d+).*?(/dev/ptp\d+) lost holdover lock"
    )
    degraded_start, degraded_end = stage_bounds["degraded_preset_sent"]
    recovery_start, _ = stage_bounds["restore_preset_sent"]
    for interface, phc in phc_pairs:
        device_name = f"/dev/ptp{phc}"
        holdover_samples = 0
        lost_samples = 0
        first_normal = None
        for line in journal.splitlines():
            match = offset_line.match(line)
            if match and match.group(2) == device_name:
                timestamp = float(match.group(1))
                if degraded_start <= timestamp <= degraded_end and match.group(3):
                    holdover_samples += 1
                if (
                    timestamp >= recovery_start
                    and not match.group(3)
                    and settled_line.match(line)
                    and first_normal is None
                ):
                    first_normal = timestamp - recovery_start
                continue
            match = lost_line.match(line)
            if (
                match
                and match.group(2) == device_name
                and degraded_start <= float(match.group(1)) <= journal_end
            ):
                lost_samples += 1
        print(
            f"  {interface}: holdover lines {holdover_samples}; "
            f"lost-lock {lost_samples}; back to NMEA "
            f"{'not observed' if first_normal is None else f'{first_normal:.1f}s'}"
        )
        required = 0.9 * max(degraded_s - 10, 1)
        if holdover_samples < required:
            problems.append(
                f"{interface}: only {holdover_samples} holdover lines "
                f"(need {required:.0f})"
            )
        if lost_samples:
            problems.append(f"{interface}: lost holdover lock")
        if first_normal is None or first_normal > 30:
            problems.append(
                f"{interface}: normal NMEA steering did not resume within 30s"
            )
    if problems:
        ts2phc_ok = False
        for problem in problems:
            print(f"  FAIL: {problem}")

for _, _, fd in phc_handles:
    os.close(fd)

degraded_states = [int(row["pllb"], 16) for _, row in degraded]
recovered_states = [int(row["pllb"], 16) for _, row in recovered]
holdover_seen = any(state & 1 for state in degraded_states)
relock = next((elapsed for elapsed, row in recovered if row["pllb"] == "0x44"), None)
last_lock_loss = max(
    (
        index
        for index, (_, row) in enumerate(recovered)
        if row["pllb"] != "0x44" or row["lock"] != "locked"
    ),
    default=-1,
)
continuous_lock = recovered[last_lock_loss + 1:]
continuous_lock_start = (
    continuous_lock[0][0] if continuous_lock else None
)
steady_start = (
    None
    if continuous_lock_start is None
    else continuous_lock_start + recovery_settle_s
)
lock_samples = [
    (elapsed, float(row["phase_ns"]))
    for elapsed, row in continuous_lock
    if row["branch"] == "true"
    and steady_start is not None
    and elapsed >= steady_start
]
print(f"CSV: {output}")
print(f"PLLB automatic holdover observed: {holdover_seen}")
print(f"PLLB first 0x44 after restore: {relock if relock is not None else 'not observed'} s")

sample_span = lock_samples[-1][0] - lock_samples[0][0] if len(lock_samples) >= 2 else 0
sample_coverage = len(lock_samples) / max(sample_span, 1)
if sample_span >= min_slope_window_s and sample_coverage >= 0.75:
    xs = [elapsed / 60 for elapsed, _ in lock_samples]
    ys = [phase for _, phase in lock_samples]
    mx, my = statistics.mean(xs), statistics.mean(ys)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum(
        (x - mx) ** 2 for x in xs
    )
    print(
        f"Locked recovery phase slope after 300s settling: "
        f"{slope:+.3f} ns/min over {sample_span / 60:.1f} min"
    )
else:
    slope = None
    print(
        f"Steady locked recovery span: {sample_span / 60:.1f} min "
        f"(need at least 10.0 min after 300s settling)"
    )

if not holdover_seen:
    print("RESULT=FAIL reason=PLLB-did-not-enter-automatic-holdover")
    sys.exit(1)
if 0x44 not in recovered_states:
    print("RESULT=FAIL reason=PLLB-did-not-relock")
    sys.exit(1)
if not continuous_lock or recovered[-1][1]["pllb"] != "0x44" or recovered[-1][1]["lock"] != "locked":
    print("RESULT=FAIL reason=PLLB-not-locked-at-completion")
    sys.exit(1)
if slope is None:
    print(
        "RESULT=FAIL reason=insufficient-continuous-locked-recovery "
        f"span_s={sample_span:.1f} coverage={sample_coverage:.3f}"
    )
    sys.exit(1)
if abs(slope) > slope_limit:
    print(
        f"RESULT=FAIL reason=recovery-walk slope_ns_per_min={slope:+.3f} "
        f"limit={slope_limit:g}"
    )
    sys.exit(1)
if not ts2phc_ok:
    print("RESULT=FAIL reason=ts2phc-holdover-check")
    sys.exit(1)
print(
    "RESULT=PASS step=gnss-receiver-loss "
    f"ts2phc_holdover={'PASS' if phc_pairs is not None else 'WARNING'}"
)
PY
