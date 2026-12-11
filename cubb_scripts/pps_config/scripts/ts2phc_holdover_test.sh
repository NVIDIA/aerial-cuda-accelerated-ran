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

# Emulated NMEA loss on the server: checks that ts2phc keeps every NIC PHC on
# the DPLL 1PPS while the GNSS time of day is gone (ts2phc.holdover, ts2phc 4.4+).
# For the run ts2phc reads the receiver through nmea_relay.py (a pseudo-terminal):
#   baseline: pass -> loss: nofix (RMC status V) or silent -> recovery: pass
# Reference: CLOCK_REALTIME - PHC per NIC, once a second. System time follows
# GP52 <- PLLB and the PHCs follow the same PLLB 1PPS through ts2phc, so the value
# stays at its baseline while ts2phc holds over and drifts once it stops steering.
# ts2phc-lls-c1 gets a runtime override (/run) for the run; on exit, including
# Ctrl-C, the override is removed and the unit restarted from its own config.
set -u
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=common.sh
. "$SCRIPT_DIR/common.sh"
BASE_MIN=2 LOSS_MIN=10 REC_MIN=3 MODE=silent LIMIT=100 NOHOLD=0 OUT=""
usage() {
  cat <<EOF
usage: sudo $0 [options]

Emulates a GNSS time-of-day loss for ts2phc on the server and checks that the
NIC PHCs keep following the DPLL 1PPS (ts2phc.holdover, ts2phc 4.4+).
Phases: baseline -> loss -> recovery.

Options:
  --nmea nofix|silent  loss type: RMC status V, or no sentences (default $MODE)
  --baseline MIN       baseline before the loss (default $BASE_MIN)
  --loss MIN           loss duration (default $LOSS_MIN)
  --recover MIN        logging after the NMEA returns (default $REC_MIN)
  --limit NS           pass limit for |CLOCK_REALTIME - PHC drift| (default $LIMIT)
  --no-holdover        run ts2phc with ts2phc.holdover 0 (reference run; INFO)
  --out DIR            new or empty output directory (default /var/log/lls-c1-ts2phc-holdover/<date_time>_<pid>)
  -h, --help           show this help

Prerequisite: ts2phc-lls-c1 running ts2phc 4.4+ with ts2phc.holdover set
(install_ts2phc.sh, then ts2phc_server.sh).
Examples:
  sudo $0 --nmea nofix --loss 10
  sudo $0 --nmea silent --baseline 5 --loss 30 --recover 10
EOF
  exit "${1:-0}"
}
num() { [[ "${2:-}" =~ ^[0-9]+$ ]] || { echo "$1 needs a whole number"; exit 2; }; }
while [ $# -gt 0 ]; do
  case "$1" in
    --nmea)     case "${2:-}" in nofix|silent) MODE=$2 ;; *) echo "--nmea nofix|silent"; exit 2 ;; esac; shift 2 ;;
    --baseline) num "$1" "${2:-}"; BASE_MIN=$2; shift 2 ;;
    --loss)     num "$1" "${2:-}"; LOSS_MIN=$2; shift 2 ;;
    --recover)  num "$1" "${2:-}"; REC_MIN=$2; shift 2 ;;
    --limit)    num "$1" "${2:-}"; LIMIT=$2; shift 2 ;;
    --no-holdover)   NOHOLD=1; shift ;;
    --out)      [ $# -ge 2 ] || { echo "--out needs DIR"; exit 2; }; OUT=$2; shift 2 ;;
    -h|--help)  usage 0 ;;
    *) echo "unknown arg: $1"; usage 2 ;;
  esac
done
[ "$BASE_MIN" -gt 0 ] && [ "$LOSS_MIN" -gt 0 ] && [ "$REC_MIN" -gt 0 ] || { echo "--baseline, --loss and --recover must be > 0"; exit 2; }
# A previous run's results are never overwritten.
# Every output file is written fresh: --out must be a new or empty directory.
[ -z "$OUT" ] || [ ! -e "$OUT" ] || { [ -d "$OUT" ] && [ -z "$(ls -A "$OUT")" ]; } \
  || { echo "RESULT=FAIL reason=output-exists ($OUT is not a new or empty directory; choose a new --out)"; exit 2; }
[ "$(id -u)" = 0 ] || { echo "RESULT=FAIL reason=run-as-root"; exit 2; }
why=$(pps_sys_writer_ok) || { echo "RESULT=FAIL reason=$why (PPS mode: chronyd on GP52 is the only CLOCK_REALTIME writer)"; exit 1; }

U=ts2phc-lls-c1 UNIT=/etc/systemd/system/ts2phc-lls-c1.service CONF=/etc/linuxptp/ts2phc-lls-c1.conf
DROPDIR=/run/systemd/system/ts2phc-lls-c1.service.d DROP=$DROPDIR/zz-nmea-relay.conf
LINK=/run/lls-c1-nmea-relay MODEFILE=/run/lls-c1-nmea-relay.mode
TCONF=/run/lls-c1-ts2phc-relay.conf

# --- preconditions ---
systemctl is-active --quiet $U || { echo "RESULT=FAIL reason=$U-not-active (run ts2phc_server.sh)"; exit 1; }
[ -r "$CONF" ] && [ -r "$UNIT" ] || { echo "RESULT=FAIL reason=no-$U-config"; exit 1; }
[ -e "$DROP" ] && { echo "RESULT=FAIL reason=stale-override $DROP (another run? re-run ts2phc_server.sh)"; exit 1; }
EXEC=$(sed -n 's/^ExecStart=//p' "$UNIT" | tail -1)
BIN=${EXEC%% *}
TTY=$(awk '$1=="ts2phc.nmea_serialport"{print $2; exit}' "$CONF")
HOLDCFG=$(awk '$1=="ts2phc.holdover"{print $2; exit}' "$CONF")
case "$EXEC" in *" -f $CONF "*) ;; *) echo "RESULT=FAIL reason=unexpected-ExecStart '$EXEC'"; exit 1 ;; esac
[ -n "$TTY" ] && [ -e "$TTY" ] || { echo "RESULT=FAIL reason=no-nmea-serialport '$TTY'"; exit 1; }
if [ "$NOHOLD" = 0 ] && [ "${HOLDCFG:-0}" -le 0 ]; then
  echo "RESULT=FAIL reason=ts2phc-holdover-not-configured ($BIN $("$BIN" -v 2>&1); install_ts2phc.sh, then ts2phc_server.sh)"; exit 1
fi
[ "$NOHOLD" = 0 ] && [ "$HOLDCFG" -lt $((LOSS_MIN * 60)) ] && \
  echo "note: ts2phc.holdover $HOLDCFG s is shorter than the $((LOSS_MIN * 60)) s loss; PHCs stop being steered after it"
IFACES=$(awk '/^\[/{s=$0; gsub(/[][]/,"",s); if(s!="global") print s}' "$CONF")
MAP=""
for i in $IFACES; do
  p=$(pps_iface_phc "$i") || { echo "RESULT=FAIL reason=no-phc-for-$i"; exit 1; }
  MAP="$MAP $i=$p"
done
MAP=${MAP# }

D=${OUT:-/var/log/lls-c1-ts2phc-holdover/$(date +%Y%m%d_%H%M%S)_$$}
mkdir -p "$D" || exit 2
CSV=$D/samples.csv PHASES=$D/phases.txt
# noclobber: a run that raced into the same directory stops here.
( set -C; : > "$PHASES" ) 2>/dev/null || { echo "RESULT=FAIL reason=output-exists ($PHASES)"; exit 2; }

RELAY="" SAMPLER="" OVERRIDE=0
cleanup() {
  local rc=$?
  trap - EXIT INT TERM HUP
  [ -n "$SAMPLER" ] && kill "$SAMPLER" 2>/dev/null
  echo pass > "$MODEFILE" 2>/dev/null
  if [ "$OVERRIDE" = 1 ]; then
    systemctl stop $U
    [ -n "$RELAY" ] && { kill "$RELAY" 2>/dev/null; wait "$RELAY" 2>/dev/null; }
    rm -f "$DROP" "$TCONF"; rmdir "$DROPDIR" 2>/dev/null
    systemctl daemon-reload
    systemctl start $U
    sleep 3
    if systemctl is-active --quiet $U && [ ! -e "$DROP" ]; then
      echo "$U restored: $(systemctl show $U -p ExecStart --value | sed -n 's/.*argv\[\]=\([^;]*\);.*/\1/p')"
    else
      echo "RESULT=FAIL reason=$U-restore-failed (re-run ts2phc_server.sh)" >&2; [ "$rc" = 0 ] && rc=3
    fi
  fi
  rm -f "$MODEFILE"
  exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT; trap 'exit 143' TERM; trap 'exit 129' HUP

# --- ts2phc on the relay ---
sed "s|^ts2phc.nmea_serialport .*|ts2phc.nmea_serialport  $LINK|" "$CONF" > "$TCONF" || exit 2
if [ "$NOHOLD" = 1 ]; then
  sed -i '/^ts2phc.holdover /d' "$TCONF"
  sed -i "0,/^\[global\]/s//[global]\nts2phc.holdover         0/" "$TCONF"
fi
OVERRIDE=1
mkdir -p "$DROPDIR"
printf '[Service]\nExecStart=\nExecStart=%s\n' "${EXEC/ -f $CONF / -f $TCONF }" > "$DROP"
echo pass > "$MODEFILE"
systemctl stop $U
python3 "$SCRIPT_DIR/nmea_relay.py" --tty "$TTY" --link "$LINK" --mode-file "$MODEFILE" > "$D/relay.log" 2>&1 &
RELAY=$!
for _ in $(seq 25); do [ -L "$LINK" ] && break; sleep 0.2; done
[ -L "$LINK" ] || { cat "$D/relay.log"; echo "RESULT=FAIL reason=nmea-relay-did-not-start"; exit 1; }
systemctl daemon-reload
JS=$(date +%s)
systemctl start $U || { echo "RESULT=FAIL reason=$U-start-on-relay-failed"; exit 1; }
want=s3; [ "$NOHOLD" = 1 ] && want='s[23]'
echo "## ts2phc on the NMEA relay ($BIN, holdover $([ "$NOHOLD" = 1 ] && echo 0 || echo "$HOLDCFG") s); waiting up to 120 s for '$want' on every PHC"
t0=$SECONDS ok=0
while [ $((SECONDS - t0)) -lt 120 ]; do
  sleep 5; ok=1
  for m in $MAP; do
    journalctl -u $U --since "-5 s" -o cat 2>/dev/null | grep -qE "/dev/ptp${m#*=} offset .* $want " || ok=0
  done
  [ "$ok" = 1 ] && break
done
[ "$ok" = 1 ] || { journalctl -u $U --since "-10 s" -o cat | tail -6; echo "RESULT=FAIL reason=ts2phc-not-stable-on-relay"; exit 1; }
echo "ts2phc stable after $((SECONDS - t0)) s: $MAP"

# --- 1 Hz sampler: CLOCK_REALTIME - PHC (sub-second residual) per NIC ---
cat > "$D/sampler.py" <<'PY'
import fcntl, os, signal, struct, sys, time
csv, phase_file = sys.argv[1], sys.argv[2]
pairs = [a.split("=") for a in sys.argv[3:]]
fds = [os.open(f"/dev/ptp{p}", os.O_RDWR) for _, p in pairs]
N = 10
size = 16 + 25 * 3 * 16                                   # fixed PTP_MAX_SAMPLES array
REQ = (3 << 30) | (size << 16) | (ord('=') << 8) | 9      # PTP_SYS_OFFSET_EXTENDED
def sys_phc(fd):
    vals = []
    for _ in range(3):
        buf = bytearray(size); struct.pack_into('I', buf, 0, N)
        fcntl.ioctl(fd, REQ, buf)
        best = None
        for i in range(N):
            s0, n0, _, sp, np_, _, s1, n1, _ = struct.unpack_from('qIIqIIqII', buf, 16 + i * 48)
            t0, tp, t1 = s0 * 10**9 + n0, sp * 10**9 + np_, s1 * 10**9 + n1
            if best is None or t1 - t0 < best[0]:
                best = (t1 - t0, (t0 + t1) // 2 - tp)
        vals.append(best[1])
    d = sorted(vals)[1]
    return d - round(d / 1e9) * 10**9
signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
with open(csv, "w", buffering=1) as f:
    f.write("unix,phase," + ",".join(f"sys_minus_{i}_ns" for i, _ in pairs) + "\n")
    while True:
        time.sleep(1 - time.time() % 1 + 0.25)
        try:
            ph = open(phase_file).read().split()[-1]
        except (OSError, IndexError):
            ph = "?"
        f.write(f"{time.time():.3f},{ph}," + ",".join(str(sys_phc(fd)) for fd in fds) + "\n")
PY
# shellcheck disable=SC2086
python3 "$D/sampler.py" "$CSV" "$PHASES" $MAP &
SAMPLER=$!

TB=$((BASE_MIN * 60)) TL=$(( (BASE_MIN + LOSS_MIN) * 60 )) TE=$(( (BASE_MIN + LOSS_MIN + REC_MIN) * 60 ))
echo "===== emulated NMEA loss ($MODE): baseline $BASE_MIN min, loss $LOSS_MIN min, recovery $REC_MIN min ====="
echo "output: $D"
T0=$(date +%s) PH=baseline last=-60 lastchk=-10 ABORT=""
echo "$T0 baseline" >> "$PHASES"
while :; do
  T=$(( $(date +%s) - T0 ))
  [ "$T" -ge "$TE" ] && break
  if [ "$PH" = baseline ] && [ "$T" -ge "$TB" ]; then
    echo "$MODE" > "$MODEFILE"; PH=loss; echo "$(date +%s) loss" >> "$PHASES"
    echo "  +${T}s  NMEA $MODE"
  elif [ "$PH" = loss ] && [ "$T" -ge "$TL" ]; then
    echo pass > "$MODEFILE"; PH=recovery; echo "$(date +%s) recovery" >> "$PHASES"
    echo "  +${T}s  NMEA restored"
  fi
  if [ $((T - lastchk)) -ge 10 ]; then
    lastchk=$T
    if ! ABORT=$(pps_sys_writer_ok); then
      echo "  +${T}s  ABORT: $ABORT (system time is the reference; rerun when the node is back in PPS mode)"
      break
    fi
  fi
  ABORT=""
  if [ $((T - last)) -ge 60 ]; then
    last=$T
    echo "  +${T}s/${TE}s  $PH  sys-PHC: $(tail -1 "$CSV" 2>/dev/null | cut -d, -f3-)  ts2phc: $(journalctl -u $U --since -2s -o cat 2>/dev/null | grep -E 'offset|lost' | tail -1)"
  fi
  sleep 1
done
TEND=$(date +%s)
echo "$TEND end" >> "$PHASES"
SAMPLER_OK=1; kill -0 "$SAMPLER" 2>/dev/null || SAMPLER_OK=0
kill "$SAMPLER" 2>/dev/null; wait "$SAMPLER" 2>/dev/null; SAMPLER=""
[ -n "$ABORT" ] && { echo "RESULT=FAIL step=ts2phc-holdover reason=$ABORT out=$D"; exit 1; }
[ "$SAMPLER_OK" = 1 ] || { echo "RESULT=FAIL step=ts2phc-holdover reason=sampler-exited-early out=$D"; exit 1; }
journalctl -u $U --since "@$JS" --until "@$TEND" -o short-unix --no-pager > "$D/ts2phc.log" 2>/dev/null

echo "===== summary ====="
# shellcheck disable=SC2086
python3 - "$D" "$LIMIT" "$NOHOLD" "$MODE" $MAP <<'PY' | tee "$D/summary.txt"
import re, statistics as st, sys
d, lim, nohold, mode = sys.argv[1], float(sys.argv[2]), sys.argv[3] == "1", sys.argv[4]
pairs = [a.split("=") for a in sys.argv[5:]]
bounds = [(float(t), p) for t, p in (l.split() for l in open(f"{d}/phases.txt"))]
def phase(t):
    ph = None
    for b, p in bounds:
        if t >= b: ph = p
    return ph
rows = [l.rstrip("\n").split(",") for l in open(f"{d}/samples.csv")][1:]
lo = [b for b, p in bounds if p == "loss"][0]; re0 = [b for b, p in bounds if p == "recovery"][0]
end = [b for b, p in bounds if p == "end"][0]
loss_s = re0 - lo
dur = {"baseline": lo - bounds[0][0], "loss": loss_s, "recovery": end - re0}
ok = True
print(f"NMEA loss: {mode}, {loss_s:.0f} s; ts2phc.holdover {'0 (reference run)' if nohold else 'on'}")
print("CLOCK_REALTIME - PHC drift from baseline mean (ns):")
for k, (ifc, _) in enumerate(pairs):
    v = {p: [float(r[2 + k]) for r in rows if r[1] == p and len(r) > 2 + k] for p in ("baseline", "loss", "recovery")}
    short = [f"{p} {len(v[p])}/{dur[p]:.0f}" for p in v if len(v[p]) < 0.8 * dur[p] or not v[p]]
    if short:
        print(f"  {ifc}: too few 1 Hz samples ({', '.join(short)} s; want >= 80%)"); ok = False; continue
    m0, s0 = st.mean(v["baseline"]), st.pstdev(v["baseline"])
    dl = [x - m0 for x in v["loss"]]; dr = [x - m0 for x in v["recovery"]]
    mx = max(abs(x) for x in dl); endv = st.mean(dl[-30:])
    slope = (dl[-1] - dl[0]) / max(len(dl) - 1, 1)
    print(f"  {ifc:10s} baseline {m0:8.1f} std {s0:5.1f} | loss max|d| {mx:8.1f} end {endv:+8.1f} (~{slope:+.3f} ns/s) | recovery max|d| {max(abs(x) for x in dr):7.1f} last 30 s {st.mean(dr[-30:]):+7.1f}")
    if mx > lim: ok = False
pat = re.compile(r"^(\d+\.\d+) .*?(/dev/ptp\d+) offset\s+(-?\d+) s(\d) freq\s+\S+( holdover)?")
lost = re.compile(r"^(\d+\.\d+) .*?(/dev/ptp\d+) lost holdover lock")
stats = {}
for l in open(f"{d}/ts2phc.log"):
    m = pat.match(l) or lost.match(l)
    if not m: continue
    t, dev = float(m.group(1)), m.group(2)
    ph = phase(t)
    if ph not in ("baseline", "loss", "recovery"): continue
    s = stats.setdefault((dev, ph), {"n": 0, "hold": 0, "lost": 0, "mx": 0, "tail": [], "first": None})
    if m.re is lost:
        s["lost"] += 1; continue
    off = abs(int(m.group(3))); s["n"] += 1; s["mx"] = max(s["mx"], off)
    if m.group(5): s["hold"] += 1
    if ph == "recovery" and not m.group(5) and s["first"] is None: s["first"] = t - re0
    if ph == "recovery" and t > end - 60: s["tail"].append(off)
print("ts2phc journal per PHC (offset lines / with 'holdover' / 'lost holdover lock' / max|offset| ns):")
for ifc, p in pairs:
    dev = f"/dev/ptp{p}"
    b, l, r = (stats.get((dev, ph), {"n": 0, "hold": 0, "lost": 0, "mx": 0, "tail": [], "first": None}) for ph in ("baseline", "loss", "recovery"))
    print(f"  {ifc:10s} baseline {b['n']}/-/-/{b['mx']} | loss {l['n']}/{l['hold']}/{l['lost']}/{l['mx']} | "
          f"recovery {r['n']}/{r['hold']}/-/{r['mx']}, back to NMEA after {r['first'] if r['first'] is None else round(r['first'])} s")
    if not nohold:
        if l["lost"] or l["hold"] < 0.9 * (loss_s - 10): ok = False
        if r["first"] is None or r["first"] > 30 or len(r["tail"]) < 30 or max(r["tail"] or [1e9]) > 100: ok = False
print(f"LIMIT={lim:.0f}")
print("VERDICT=INFO" if nohold else ("VERDICT=PASS" if ok else "VERDICT=FAIL"))
PY
v=$(awk -F= '/^VERDICT=/{print $2}' "$D/summary.txt")
case "$v" in
  PASS) echo "RESULT=PASS step=ts2phc-holdover nmea=$MODE out=$D" ;;
  INFO) echo "RESULT=INFO step=ts2phc-holdover nmea=$MODE holdover=0 out=$D" ;;
  *)    echo "RESULT=FAIL step=ts2phc-holdover nmea=$MODE out=$D"; exit 1 ;;
esac
