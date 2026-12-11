# MGX ARC-Pro LLS-C1 timing — complete configuration package

Self-contained materials to configure two MGX ARC-Pro hosts as an LLS-C1
server/client timing pair: the server (O-DU role) locks to GNSS and is the PTP
grandmaster and SyncE source on every directly cabled fronthaul NIC; the client
(O-RU role) follows it on one NIC. Every step lists its verification and rollback.

Status legend: **[DONE]** validated on hardware · **[TODO]** not yet delivered.
Release summary, validation results and known issues: [RELEASE_NOTES.md](RELEASE_NOTES.md).

## Quick start

All node scripts are in `scripts/` and run as root on the node
(`collect_configs.sh` runs from a controller host); the step scripts print
`RESULT=PASS|FAIL`, and the wrappers and test scripts take `-h`/`--help`.

**Prerequisite:** the TH500 GP52/GP72 PPS kernel driver (module
`th500_gp52_gp72_pps`) is installed and loaded on both nodes. It is provided
separately and is not installed, started or removed by these scripts (§4).

Configure the **server first**, then the client:

```bash
sudo ./setup_pps.sh --role server [--with-synce]     # on the GNSS node
sudo ./setup_pps.sh --role client [--with-synce]     # on the client node
sudo ./status.sh                                     # either node: time_error_warnings=0
```

On a node whose NICs are not yet in real-time-clock mode, the first run sets
`REAL_TIME_CLOCK_ENABLE=1` and stops: reboot the node (`sudo reboot`), then run
the same command again (§3). Re-runs on an installed node can add
`--skip-packages`.

## Run order

`setup_pps.sh` runs these steps in order and stops at the first failure. Each
step is also a standalone script.

| # | Step | Server | Client |
|---|---|---|---|
| 1 | NIC clock mode (§3) | `REAL_TIME_CLOCK_ENABLE=1` on every board NIC | same |
| 2 | clean start (below) | `stop_all.sh --keep-dpll server` | `stop_all.sh --keep-dpll client` |
| 3 | packages (§3) | apt install | same |
| 4 | GP52/GP72 driver check (§4) | module loaded (prerequisite); latency defaults when none are set (skip: `--no-driver-params`) | same |
| 5 | | `dpll_common_path.sh --role server` (§5) | `ptp4l_role.sh --role client` (§9) |
| 6 | | `chrony_gp52.sh` (§6) | `dpll_common_path.sh --role client` (§5) |
| 7 | | `dpll_lls_c1_server.sh` (§7) | `chrony_gp52.sh` (§6) |
| 8 | | `ts2phc_server.sh` (§8) | client settle: PLLB, GP52 and chrony re-lock |
| 9 | | `ptp4l_role.sh --role server` (§9), then `gp72_comparator.sh --setup` (§10.1; skip: `--no-comparator`) | optional `--with-comparator` (§10) |
| 10 | optional `--with-synce` (§11) | `synce_role.sh --role server` (ESMC on every NIC) | `synce_role.sh --role client` (NIC0) |
| 11 | boot persistence (§12) | `lls_c1_boot.sh install` (skip: `--no-persist`) | same |

The client runs `ptp4l` before its DPLL step on purpose: its NIC 1PPS perout is
armed only after the PHC has stepped onto the server time (§9).

Interfaces are detected (see [§14 Multi-NIC](#14-multi-nic-3-cx8-asics)): the
server defaults to one port on every board NIC (NIC0 first = primary, the rest
are secondary links on the PTP plane only); the client defaults to `aerial00`
and takes exactly one `--iface` interface name. GNSS serial defaults to
`/dev/ttyACM0`.

## Services installed per setup

What each setup leaves enabled (✔) or disabled (–) on the node. "Custom" units
are written by these scripts; "stock" units come with the OS packages or with
`cubb_scripts/install/install_services.sh`.

| Unit | Kind | PPS server | PPS client | Legacy server | Legacy client |
|---|---|---|---|---|---|
| `chrony.service` (GP52 → `CLOCK_REALTIME`) | stock + `conf.d/mgx-gp52.conf` | ✔ | ✔ | – | – |
| `ts2phc-lls-c1.service` (GNSS → every NIC PHC) | custom | ✔ | – | – | – |
| `ptp4l.service` (`/etc/ptp.conf`) | stock | ✔ master | ✔ slave | ✔ master | ✔ slave |
| `phc2sys.service` (PHC → `CLOCK_REALTIME`) | stock | – | – | ✔ | ✔ |
| `phc2sys-lls-c1-nics.service` (secondary PHCs ← primary) | custom | – | – | ✔ when > 1 NIC | – |
| `lls-c1-links.service` (fronthaul links up at boot) | custom | ✔ | ✔ | – | – |
| `lls-c1-clockclass.service` (GNSS state → PTP `clockClass`, §9) | custom | ✔ | – | – | – |
| `lls-c1-esmc.service` (SyncE ESMC sender) | custom | `--with-synce` | – | `--with-synce` | – |
| `synce` Docker container (`synced`, not a systemd unit) | DOCA Firefly | – | `--with-synce` | – | `--with-synce` |
| `dpll-comparator-logger.service` | custom | ✔ GP72 comparator (`--no-comparator` skips) | `--with-comparator` | – | – |
| stock `ts2phc.service` | stock | – | – | – | – |

Also written: `/etc/linuxptp/ts2phc-lls-c1.conf` (server),
`/etc/udev/rules.d/99-pps-gp52.rules` (`/dev/pps-gp52`), `/etc/synced/synced.conf`
(SyncE client), `/etc/lls-c1-timing-mode` (`pps` or `legacy`),
`/etc/lls-c1-boot.conf` (`lls-c1-links` interface list, §12) and, when the file
sets none, the latency `options` line in
`/etc/modprobe.d/th500_gp52_gp72_pps.conf` (driver step, §4). The GP52/GP72
kernel driver is a prerequisite and is not in this table: these scripts never
install, stop or remove it. The SiT95316
DPLL registers are volatile and are not a service: re-run the setup after a
power cycle (§12). `status.sh` lists every unit above with its state.

## One-launch bring-up and rollback

Two wrappers drive a whole node instead of running the per-step scripts by hand
(run the server node first, then the client):

| Script | Result | Writers |
|---|---|---|
| `scripts/setup_pps.sh --role server\|client` | **PPS** config (all steps above, fail-fast) | GP52 → chrony → `CLOCK_REALTIME`; ts2phc/ptp4l → NIC PHC |
| `scripts/setup_legacy.sh --role server\|client` | **legacy** config (rollback) | ptp4l → NIC PHC; phc2sys → `CLOCK_REALTIME` |

They are inverses and safe to toggle: `setup_pps.sh` disables `phc2sys` (chrony
owns `CLOCK_REALTIME`); `setup_legacy.sh` disables the GP52 chrony + ts2phc path
and re-enables the stock `ptp4l + phc2sys` units (as
`cubb_scripts/install/install_services.sh` installs). See each script's `--help`
for the options and examples; both use the same option layout.
`setup_legacy.sh --preflight` is a read-only dry run (checks everything, changes
nothing); `DRYRUN=1 setup_pps.sh` resolves interfaces and generates configs only.

### Clean start, stop and uninstall

Every setup starts from a clean node: `setup_pps.sh` and `setup_legacy.sh` first
run [`scripts/stop_all.sh`](scripts/stop_all.sh), so a re-run, a role swap or a
mode switch never inherits services from an earlier setup. Each item is only
touched when present, so on a clean node it prints `stopped: none`.

| Script | What it does |
|---|---|
| `sudo ./stop_all.sh` | stops **and disables** (no start at boot) every timing service of both roles and both modes: `dpll-comparator-logger`, `lls-c1-esmc`, `lls-c1-clockclass`, `ts2phc-lls-c1`, `ts2phc`, `phc2sys-lls-c1-nics`, `phc2sys`, `ptp4l`, `chrony`, `lls-c1-links`; stops the `synce` container; disarms the NIC 1PPS perout on every PHC; restores the DPLL role profiles to factory (below). Deletes nothing. |
| `sudo ./uninstall_all.sh --yes` | runs `stop_all.sh`, then removes every unit and file these scripts installed: the custom units above, the `synce` container and `/etc/synced`, `/etc/linuxptp/ts2phc-lls-c1.conf`, `/usr/local/sbin/ts2phc` (`install_ts2phc.sh`), the chrony GP52 conf, the udev rule, `/usr/local/lib/lls-c1*` and `/etc/lls-c1-*` (including `/etc/lls-c1-boot.conf`). Keeps the OS packages, the stock `ptp4l`/`phc2sys` units and `/etc/ptp.conf` (disabled), the DOCA Firefly image, `/var/log/dpll-comparator/`, the GP52/GP72 kernel driver and its latency `options` in `/etc/modprobe.d/th500_gp52_gp72_pps.conf`. |
DPLL role profiles that `stop_all.sh` restores to factory:

| Profile | Registers |
|---|---|
| server (GNSS LLS-C1, §7) | PLLB IntSync generator `0x1b:51/54/55`, IntSync route `0x00:0x40`, page `0x0B` 0.1 mHz loop |
| comparator (client §10, server §10.1) | PLLA priority `0x01:0x16..0x1b`, ZDB/TDC `0x0a:1e/1f/2b`, output enables `0x00:0x24`; removes `/run/lls-c1-gp72-comparator.state` |

The setup wrappers pass `--keep-dpll <role>` so that the profile of the role
being set up again stays in place (a server re-run does not restart its
0.1 mHz lock and settling). `setup_legacy.sh` keeps the server profile only with `--with-synce`.
`dpll_common_path.sh` then keeps a locked server PLLB whose input masks and
priority table are already at target (no restart, so no relock). A client
PLLB is always reprogrammed and restarted, because its NIC 1PPS was disarmed.

Toggle detail worth knowing: `setup_legacy.sh` seeds the server (grandmaster) NIC PHC onto the **TAI**
  timescale before starting `phc2sys`, when the PHC is more than one second
  from `CLOCK_TAI`. The seed runs only after competing writers are stopped and
  the system clock baseline checks out. When `chronyd` is running, its leap
  status must be Normal, Insert, or Delete. The kernel must also report the
  clock synchronized (`STA_UNSYNC` clear), including when `chronyd` is not
  running, and `CLOCK_REALTIME` must sit inside the expected UTC range. It then
  resets the server PHC frequency adjustment to 0: the PHC free-runs on the NIC
  oscillator, and the last `ts2phc` correction (measured +0.9 ppb) would
  otherwise drift legacy time by about 2 µs/h against GNSS. O-RAN fronthaul
  frame timing is anchored to TAI; in PPS mode `ts2phc` provides that from GNSS,
  but a GPS-less ptp4l grandmaster would otherwise free-run on UTC (~37 s off),
  which makes the RU drop every downlink (`LATE_TX ... packets in the past`).
  The client inherits TAI via ptp4l.

## Checking status and time error

Both wrappers end with a `HINT` block listing the checks for the configuration they
just applied. [`scripts/status.sh`](scripts/status.sh) (read-only) runs them all:
services, PHC vs `CLOCK_TAI`, and a **time error and jitter** section that compares each
servo with a health threshold over the last ~30 s and prints OK/WARN (journal-based
checks are rated on the mean rms, ts2phc on its max \|offset\| over 30 s; the worst
`max` is shown but a lone spike is PHC read jitter, not clock error), then
`time_error_warnings=N` in the summary line. Root is not required: without it,
checks that need root print `SKIP (needs root)` and are not counted.
`status.sh -h` prints the usage.

| Case | Servo / check | Healthy (settled) |
|---|---|---|
| PPS server | `ts2phc` offset per NIC PHC vs GNSS 1PPS (`journalctl -u ts2phc-lls-c1`) | max \|offset\| ≤ 100 ns |
| | secondary NIC PHC − primary PHC (direct read) | ≤ 100 ns |
| | chrony `CLOCK_REALTIME` − GP52 (`chronyc tracking`), GP52 `#*`; GP52 sample std-dev (`chronyc sourcestats`) | ≤ 100 ns each |
| | end to end: `CLOCK_REALTIME` − GNSS (primary PHC, −37 s TAI−UTC; PCIe read, see "Known offsets" below) | ≤ 300 ns (≈ 0 after `calibrate_gp52_gp72.sh`; about −360 ns with driver latency parameters 0) |
| | GP72 − GNSS 1PPS: the logger's latest sample, else one TDC read (`gp72_comparator.sh --read`, §10.1; root only) | ≤ 300 ns (includes the PLLB output phase vs GNSS input, which walks after a relock) |
| | ts2phc NMEA time of day (journal: `holdover`, `lost holdover lock`, stale `RMC` lines, §8.1) | none in the last 30 s |
| PPS server and client | PTP grandmaster `clockClass` (`pmc 'GET PARENT_DATA_SET'`, §9) | 6 |
| PPS client | `ptp4l` `master_offset` and mean `rms` (`pmc 'GET TIME_STATUS_NP'`, journal) | ≤ 100 ns |
| | chrony `CLOCK_REALTIME` − GP52; GP52 sample std-dev | ≤ 100 ns each |
| | end to end: `CLOCK_REALTIME` − PHC (GNSS via PTP, −37 s) | ≤ 300 ns |
| | optional SMA comparator, server − client 1PPS (`analyze_comparator.sh`) | stable mean (uncalibrated) |
| legacy server | `phc2sys` `CLOCK_REALTIME` − PHC (−37 s) mean `rms` | ≤ 100 ns |
| | secondary NIC PHC − primary PHC (direct read) | ≤ 100 ns |
| | `phc2sys-lls-c1-nics` mean `rms` per secondary NIC | ≤ 100 ns |
| legacy client | `ptp4l` `master_offset` / mean `rms` | ≤ 100 ns |
| | `phc2sys` `CLOCK_REALTIME` − PHC mean `rms` | ≤ 100 ns |
| SyncE server | QL sent (`/run/lls-c1-esmc.state`) and `esmc_server.py --status` | `ql=PRC` (EEC1 = DPLL not GNSS-locked, in the first 10 s after boot, or locked and in the 300 s wait-to-restore after a loss or a daemon restart) |
| SyncE client | `synced` log `Group #0: is in ...` | latest state `TRACKING` |

The thresholds are health indicators for a settled node, not O-RAN limits.
They are set from 1 h KPI runs (see "Results, PPS vs legacy" below): every
hardware-referenced value stayed within 75 ns idle and under load, so 100 ns
leaves margin. `CLOCK_REALTIME` − PHC is a PCIe read of the NIC clock; under
RDMA load 10–12 % of single reads exceed 100 ns (p99 ~165 ns, clock itself
unchanged), hence 300 ns. GP72 − GNSS also carries the PLLB output phase
versus its GNSS input, which differs per lock and walks after a relock, hence
300 ns. Expect WARN for 2–3 min after a load step (chrony re-learns the CPU
counter frequency, up to ~1 µs) and while PLLB is walking after a relock
(GP72 − GNSS can exceed ±300 ns, §7).

A **settled** section follows, because a loop can read locked while it is still
converging (PLLB needs 1–2 h after a relock). It is informational only: it does
not add to `time_error_warnings`. Each line is SETTLED, SETTLING or UNKNOWN, and an
`overall` line follows. In PPS mode the same PLLB verdict is appended to the
`CLOCK_REALTIME` − PHC and comparator lines; before the 30-minute window is
complete it reads `SETTLING (slope N/A; window M/30 min; N usable samples)`.

| Line | SETTLED when |
|---|---|
| PLLB wander (comparator logger running; server GP72 − GNSS, client SMA server − client) | over the last 30 min, six 5-minute medians of the locked `branch=true` samples have a fitted \|slope\| ≤ `SETTLE_SLOPE` (default 1) ns/min, and the newest median is within ±`SETTLE_GAP` (default 10) ns of the 30-minute median |
| PLLB incomplete window | SETTLING with slope N/A until all six 5-minute bins are at least 80% populated |
| PLLB fallback (no logger/comparator data) | ≥ `SETTLE_MIN` (default 90) min since the later of the last PLLB status change (`/run/lls-c1-pllb.state`, written by `lls-c1-esmc`, or by `lls-c1-clockclass` while ESMC is not running) and the last DPLL write session (`/run/lls-c1-dpll-write.stamp`, touched by `pps_dpll_lock`). `>=` means the record starts when that daemon started; UNKNOWN when neither file exists (e.g. a client without a logger) |
| ts2phc servo (server) | every PHC in state `s3` over the last 30 s (`s2` also counts when the ts2phc config sets no `servo_offset_threshold`, §8.1) |
| ptp4l port (client) | `SLAVE`, ptp4l up ≥ 5 min, no port state change in the journal for 5 min |
| chrony GP52 | GP52 selected (`#*`), \|residual freq\| and skew < 0.05 ppm |

**Known offsets (MGX ARC-Pro, measured on two boards).**
No servo carries a timing offset: the chrony GP52 refclock has no offset, and
ts2phc `extts_correction`, ptp4l `delayAsymmetry` and the DPLL phase are all 0.
The only correction is the GP52/GP72 driver's static latency parameters, set by
`calibrate_gp52_gp72.sh` ("Calibration", below).

- *GP52 vs NIC timestamp path, about −360 ns with the driver parameters at 0.*
  chrony (GP52 ← OUT3) and ts2phc
  (NIC 1PPS input ← OUT4) lock to edges of the same PLLB, so `CLOCK_REALTIME` −
  PHC should read ≈ 0. It reads −342…−378 ns on both nodes, steady: GP52
  timestamps the DPLL 1PPS about 360 ns later than the NIC does. The NIC
  input, the DPLL outputs and the PCIe read are ruled out; the offset is in the
  Grace GP52 timestamp path (GP52 pad-to-capture latency plus the offset
  between the TSC capture counter and the ARM architectural counter). Software
  cannot split the two; their sum is what the driver's `capture_latency_ns` +
  `tsc_cpu_offset_ns` remove (measured: 209 + 157 ns), not a chrony
  offset. The reading is the
  midpoint of the `PTP_SYS_OFFSET_EXTENDED` window (~0.5 µs), which assumes a
  symmetric PCIe read: the NIC1/NIC2 PHCs sit behind one more PCIe switch,
  which adds ~224 ns to the window but moves the midpoint by < 35 ns. PCIe PTM
  (hardware cross-timestamp) is not available: the root port has no PTM
  capability.
- *TDC sign.* The PLLA/TDC code is feedback − reference; a +1000 ns shift of the
  NIC perout on the feedback input moves it by +1003…+1005 ns. All scripts
  report reference − feedback (`GP72 − GNSS`, SMA `server − client`).
- *Not a constant: PLLB output phase vs the GNSS input.* After a PLLB relock
  (GNSS loss, holdover) every PLLB output (GP52, the NIC 1PPS inputs, SMA) and
  every clock that follows them moves against GNSS: `GP72 − GNSS` walks by
  10–100 ns/min to ±250–300 ns and then steps back by ~300 ns (§7), while
  PLLB reports locked (`0x44`) and `ts2phc` holds the PHC on the PLLB output
  within ±2 ns. Relative readings (`CLOCK_REALTIME` − PHC, PTP, the SMA
  comparator) are not affected.
- *Short-term GP72 − GNSS variation (settled PLLB).* Per pulse, sd ~13 ns:
  GEN0 starts on a 32 ns TSC tick (sd 9 ns) and the GNSS input itself is
  quiet (NIC 1PPS − GNSS sd ~3 ns). Over 10–60 s, `CLOCK_REALTIME` wanders by
  sd ~8 ns (±20 ns per minute, anti-correlated with GP72 − GNSS): chrony
  steers the free-running Grace system counter from GP52 samples that scatter
  by sd ~14 ns. A longer refclock poll is worse (poll 2: per-minute ±40 ns;
  poll 4: ±300 ns) because the counter's frequency wander is then not
  followed, so `poll 0` is kept.
Right after a mode switch, expect the larger start-up values to persist for a
minute or so.

**Calibration (PPS mode, server first, then client).**
[`scripts/calibrate_gp52_gp72.sh`](scripts/calibrate_gp52_gp72.sh) sets the
driver's static latency parameters, writes them to
`/etc/modprobe.d/th500_gp52_gp72_pps.conf` and reloads the module (chrony is
stopped around `systemctl restart th500-gp52-gp72-pps`; this is the one script
that restarts the driver, and it needs that unit). Each step measures, applies
the correction, measures again and checks the slope before accepting it; a
failed step restores the previous values, which are also printed as
`ROLLBACK`.

| Step | Parameter | Driven to 0 | Measured with |
|---|---|---|---|
| input (both roles) | `tsc_cpu_offset_ns` (`capture_latency_ns` kept: only the sum is observable) | `CLOCK_REALTIME` − primary PHC | median of 15 `PTP_SYS_OFFSET_EXTENDED` reads |
| output (server) | `output_latency_ns` | GP72 − GNSS on the DPLL TDC | mean over `--window` (300 s) of the comparator logger, PLLA and PLLB locked |
| output (client) | `output_latency_ns` | — (no GNSS reference) | the server's value, `--output-latency N` |

```bash
sudo ./calibrate_gp52_gp72.sh --check                 # measure only (both nodes)
sudo ./calibrate_gp52_gp72.sh                         # server: input, then output
sudo ./calibrate_gp52_gp72.sh --output-latency <N>    # client: input; N from the server's RESULT line
```

`setup_pps.sh` starts from the calibrated defaults (§4), so calibration is a
per-node refinement. Both residuals include the PLLB output phase, which walks
for 1–2 h after any DPLL relock (`setup_pps.sh`, power cycle), so the script
reads the status.sh settled section once before changing anything:

- any measured step (input, or the server output step) needs
  `overall: SETTLED`, else `RESULT=FAIL reason=not-settled (...)` and nothing
  is changed;
- the output step also needs the 30-minute GP72 − GNSS wander verdict SETTLED,
  else it is skipped (`output=skipped(pllb-not-settled)`);
- `--check` is not gated: it measures, prints `WARN: node not SETTLED` when
  the node is not, reports `settled=0|1` in its `RESULT` line, and fails when a
  measurement fails;
- `--force` overrides both gates (not recommended: the result absorbs a
  phase that is still moving).

Ctrl-C during a run restores the previous parameters and restarts chrony.
Options: `[--iface IFACE] [--check] [--input-only | --output-only]
[--output-latency NS] [--window SEC] [--tol NS] [--iter N] [--force]`
(`--iter`: maximum corrections per step, default 3).

Limits. The output result also absorbs the PLLB output phase vs the GNSS
input of the current lock, which differs from lock to lock (two locks on the same board: −38 and
+31 ns); re-run `--check` after a PLLB relock. Accepted residual: ±10 ns
(`--tol`); a 5-minute GP72 mean repeats within a few ns on a settled lock.

**KPI runs (either mode).** `status.sh` shows one reading per value; a single
`CLOCK_REALTIME` − PHC or GP72 − GNSS reading scatters by ±20–30 ns, so judge
timing error on a KPI run.
[`scripts/kpi_test.sh`](scripts/kpi_test.sh) (read-only, except that it may
start the comparator logger, which sets and restores the TDC debug tap) runs one window on a
node and writes `kpi.csv`, `gp72.csv` (server), `journal.txt` and `report.txt`:

```bash
sudo ./kpi_test.sh --duration 3600          # on each node, same window
```

It combines [`scripts/kpi_collect.py`](scripts/kpi_collect.py) (1 Hz:
`CLOCK_REALTIME` − primary PHC over PCIe, system time at each GP52 1PPS edge,
`ptp4l` and chrony offsets, GP72 driver counters), the GP72 comparator logger on
the server (GP72 − GNSS 1PPS on the DPLL TDC: `CLOCK_REALTIME` − GNSS measured
in hardware at the DPLL pins, the most direct check of system time against
GNSS on this board), and the ts2phc / ptp4l / phc2sys journal. A running
comparator logger is reused. [`scripts/kpi_report.py`](scripts/kpi_report.py)
prints n, min, max, mean, std, peak-to-peak, |x| p99, |x| max and MTIE
(1/10/100 s) per series. It also runs on saved files:

```bash
./kpi_report.py server=kpi_server.csv client=kpi_client.csv \
    --gp72 server=gp72.csv --journal server=journal.txt  # journalctl -o short-unix dump
```

`kpi_test.sh` fails the run if either the total 1 Hz sample count or the
primary `CLOCK_REALTIME` − PHC sample count is below 90% of the requested
window. When a GP72 or SMA comparator is enabled, its valid locked sample
count must meet the same 90% requirement. This prevents an incomplete
unattended capture from being reported as a pass.

The mean is the constant time error; std, p2p and MTIE are the wander. For
PLLB-related values (GP72 − GNSS), start the window at least 1–2 h after any
DPLL reconfiguration. `--skip SEC` (anywhere on the command line) drops the
first SEC seconds of every series (e.g. a load-onset transient). MTIE is
computed on the sample timestamps, so a gap in a series does not shorten the
observation interval.

**Offline curve and PPTX report.**
[`scripts/kpi_customer_report.py`](scripts/kpi_customer_report.py) converts a
saved delivery tree into reusable PNG curves, `metrics.json`, a Markdown
summary and a widescreen engineering PPTX. It adds full MTIE/TDEV curves to
the scalar collector report and compares PPS/legacy behavior using the same
`CLOCK_REALTIME` − NIC PHC metric. Install its analysis-host-only dependencies
from [`requirements-report.txt`](requirements-report.txt); the node-side
collectors remain Python-standard-library only.

```bash
python3 -m pip install --user -r requirements-report.txt
python3 scripts/kpi_customer_report.py \
    /path/to/raw_delivery_tree --out /path/to/customer_report
```

The deck uses the board's GNSS/DPLL/PHC references. It is internal engineering
evidence, not independent Calnex packet-time-error or PRTC-B compliance
evidence. In particular, `ptp4l master_offset` is a servo metric, not
packet-level Sync, two-way, or Delay_Req TE. A one-hour capture supports MTIE
through 3,000 seconds, but TDEV only through roughly 1,000 seconds because its
estimator requires at least 3τ of phase data. The longest intervals contain
few independent observation windows; use an independently traceable, longer
run when the customer requirement calls for full compliance curves.

**Results, PPS vs legacy** (one MGX ARC-Pro server + client pair, both
calibrated, 1 h per run, same settled PLLB lock for the PPS runs). Load:
busy loops on every isolated core, two memory-bandwidth loops, and 54 Gb/s
RDMA aggregate on each node's PTP port. Load values exclude the first 3 min (onset
transient, row "load onset").

| ns unless noted | PPS idle | PPS load | Legacy idle | Legacy load |
|---|---|---|---|---|
| Server system time − GNSS at the DPLL pins (GP72 − GNSS): mean | +1.2 | +1.5 | not applicable | not applicable |
| same: std / \|max\| | 16.5 / 78 | 16.6 / 72 | not applicable | not applicable |
| Server servo: chrony last-offset std (PPS); phc2sys mean rms (legacy) | 7.3 | 7.4 | 10.7 | 61.0 |
| Server NIC PHCs vs GNSS 1PPS (`ts2phc`, \|max\|) | 3 | 3 | not disciplined | not disciplined |
| Client system time at GP52 1PPS edge: std / \|max\| | 15.0 / 56 | 17.0 / 84 | not applicable | not applicable |
| Client `CLOCK_REALTIME` − NIC PHC: std / \|max\| | 12.5 / 57 | 51.9 / 186 | 5.9 / 49 | 51.0 / 339 |
| Client `ptp4l` rms | 1.7 | 1.7 | 1.7 | 1.7 |
| Load onset (first 2–3 min) | — | chrony re-learns the counter frequency (−4.6 ppm step): up to ~1 µs | — | no transient; phc2sys error stays high |

- PPS: system time is phase-locked to GNSS (mean within ±5 ns after
  calibration) and keeps its 15–17 ns wander under load; the servo reads a
  hardware timestamp (GP52), so PCIe load does not reach it.
- Legacy has no GNSS phase path, so GNSS-related offsets are intentionally not
  reported. Its relative synchronization passed: server/client `phc2sys` mean
  rms was 10.7/8.0 ns idle and 61/55 ns loaded, while client `ptp4l` rms
  remained 1.7 ns.
- The `CLOCK_REALTIME` − PHC read is PCIe-limited under load; judge it together
  with the servo statistics rather than as an independent hardware reference.
- Receiver-side GNSS degradation (`gnss_receiver_loss_test.sh`): automatic
  DPLL holdover and recovery passed without stopping `ts2phc`, forcing a DPLL
  state, or power cycling. PLLB returned to `0x44` in 95 s; client PTP offset
  stayed within ±5 ns.
  QL EEC1 and clockClass 7 within 2 s of the loss; PRC and 6 return 300 s
  after PLLB relocks. Legacy has no GNSS phase to lose: time free-runs before,
  during and after.

**Collecting configs from both nodes.**
[`scripts/collect_configs.sh`](scripts/collect_configs.sh) runs on a
controller host with SSH access to both nodes (not on a node, no root). It
copies the live timing configuration of each node (`/etc/ptp.conf`, chrony and
udev files, the ts2phc config and unit, `/etc/synced`, the comparator logger,
the driver unit) over SSH into `<out>/<role>/`, keeping each file's absolute
path, with a `MANIFEST.txt` (status, size, SHA-256 per file). A role's previous
collection is replaced only when all required files were copied.

```bash
PPS_SERVER_HOST=<server> PPS_CLIENT_HOST=<client> ./collect_configs.sh   # both roles
PPS_SERVER_HOST=<server> ./collect_configs.sh --role server --out /tmp/cfg
```

| Option / variable | Meaning |
|---|---|
| `--role server\|client\|both` | nodes to collect (default both) |
| `--out DIR` or `PPS_COLLECT_OUT` | output directory (default `$PWD/lls-c1-configs`) |
| `PPS_SERVER_HOST`, `PPS_CLIENT_HOST` | node addresses (required for that role) |
| `PPS_SSH_USER` | SSH user (default `$USER`) |
| `PPS_SSH_PASS` | SSH password, passed to `sshpass` by environment; empty = SSH key/agent. Host keys must already be in `known_hosts` |
| `PPS_WITH_STATUS=1` | also capture a runtime `STATUS.txt` per node (services, GP52/GP72 counters, chrony, ptp4l) |

---

## 1. Target topology

```text
Server node:  GNSS ──> DPLL ──> OUT3 ──> GP52 ──> chrony ──> CLOCK_REALTIME
                        └──> NIC0/NIC1/NIC2 reference clocks
                        NICn PHC ──> ptp4l MASTER ──(fronthaul link)──┐
                                                                      │
Client node:  ptp4l SLAVE ──> NICn PHC ──> 1PPS ──> DPLL INx ──> OUT3 ──> GP52 ──> chrony ──> CLOCK_REALTIME
              (primary NIC n -> DPLL input: NIC0 IN0_N, NIC1 IN0_P, NIC2 IN1_N)

Optional measurement only (not part of the sync path). Cable server OUT9 into
client IN2_P. comparator_setup.sh runs on the client; it refuses the server
because the shared input mask would drop GNSS on IN3_N:
              server OUT9 ──SMA cable──> client IN2_P ──> PLLA/TDC comparator on the client
Optional (requested):    SyncE alongside ptp4l
```

## 2. Fixed hardware identifiers

| Item | Value |
|---|---|
| DPLL | SiT95316, I2C bus 1, address `0x69`, ACPI client `i2c-PRP0001:01` |
| DPLL inputs | IN0_N = NIC0 1PPS · IN0_P = NIC1 1PPS · IN1_N = NIC2 1PPS · IN1_P = Grace GP72 · IN2_P = SMA "PPS" · IN3_N = GNSS 1PPS |
| DPLL outputs | OUT3 → Grace GP52 · OUT4/5/6 → NIC0/1/2 1PPS in · OUT9 → SMA "PPS" · OUT11 = comparator dummy |
| NIC 1PPS pins | `mlx5_pps0` = EXTTS from the DPLL · `mlx5_pps1` = perout to the DPLL |
| NIC clock mode | `REAL_TIME_CLOCK_ENABLE=1` on every CX8 (see §3) |
| GNSS | u-blox receiver at `/dev/ttyACM0` |
| GP52 PPS device | resolve by sysfs name `th500-gp52` — never by number |

## 3. Prerequisites (both nodes)

### Packages

Stock images were found missing `i2c-tools` and `chrony`. Install these up
front (`chrony_gp52.sh` installs `chrony`; the server packages step installs
`gpsd`/`python3-gps`):

| Package | Needed for |
|---|---|
| `i2c-tools` | `i2cget`/`i2cset` — all DPLL register access |
| `chrony` | CLOCK_REALTIME discipline from GP52 |
| `linuxptp` | `ptp4l`, `pmc`, `phc_ctl` |
| `busybox` (optional) | `busybox devmem` for Grace register checks |
| `gpsd`, `python3-gps` (server) | `ubxtool`: GNSS receiver status and configuration by hand (stop `ts2phc-lls-c1` first: it owns the serial port). gpsd itself must stay off |

```bash
sudo NEEDRESTART_MODE=l apt-get install -y i2c-tools linuxptp busybox
```

On the server the packages step also installs `ubxtool`. On Ubuntu 24.04 it
ships in the `gpsd` package, whose daemon would take the GNSS serial port that
ts2phc reads. So before the install the step masks `gpsd.service`,
`gpsd.socket` and `gpsdctl@.service` and shadows the hotplug rule with an empty
`/etc/udev/rules.d/60-gpsd.rules`. Both stay in place, and uninstall keeps
them, like the package.

Install `chrony` only after `phc2sys` is stopped — the package starts
`chronyd` immediately, and two writers on CLOCK_REALTIME fight. The chrony step
script ([`scripts/chrony_gp52.sh`](scripts/chrony_gp52.sh)) does this in the
right order. `NEEDRESTART_MODE=l` stops apt from silently restarting
ptp4l/phc2sys.

### Checks

```bash
test -e /sys/bus/i2c/devices/i2c-PRP0001:01 && echo "DPLL client present"
test -L /sys/bus/i2c/devices/i2c-PRP0001:01/driver && echo "sit9531x BOUND - unbind before raw I2C" || echo "unbound OK"
```

Raw I2C to the DPLL must never be used while `sit9531x` is bound.

GNSS check (server):

```bash
sudo timeout 5 cat /dev/ttyACM0 | tr -d '\r' | awk -F, '$1 ~ /^\$..RMC$/ {s=$3} $1 ~ /^\$..GGA$/ && s != "" {printf "status=%s fix=%s sats=%s HDOP=%s\n", s, $7, $8, $9; exit}'
```

Required: `status=A fix=1`.

### NIC clock mode: `REAL_TIME_CLOCK_ENABLE=1` (both nodes)

Every board CX8 must run in real-time-clock mode, so that all PFs of an ASIC
share one PHC (3 PHCs per node). Without it the client DPLL drops the NIC's 1PPS
into holdover as soon as ptp4l steers that PHC (observed on NIC2), and every PF
gets its own PHC, which can fill the 16-entry kernel PPS table so that the GP52
driver cannot load.

`setup_pps.sh` handles this in its first step (`nic-clock-mode`), on every
detected board NIC:

- current value `True`: nothing to do;
- current `False`: it runs `mlxconfig -y -d <pci> set REAL_TIME_CLOCK_ENABLE=1`
  (unless the next-boot value is already `True`) and **stops** with
  `RESULT=FAIL reason=nic-clock-mode-needs-reboot`.

The value is stored in NIC flash, so this is a one-time change per board, but
the NIC firmware only loads it on its next reset. **Reboot the node**
(`sudo reboot`), then re-run the same `setup_pps.sh` command. A warm reboot is
enough; a cold power cycle also works. Verified on CX8 FW 40.97 (NIC0 and NIC2)
by switching the value off and back on, with a warm reboot each time.

After the reboot the boot units re-apply the runtime NIC settings (link admin
state, `tx_port_ts`, pause frames), which do not persist:

| Unit | Installed by | Applies |
|---|---|---|
| `nvidia.service` → `/usr/local/bin/nvidia.sh` | Aerial install guide ("Set Up the Boot Configuration Service") | `mst start`; `aerial0x`: link up, `tx_port_ts on`, pause off; GPU clock lock, MIG off, `nvidia-peermem`; RT/CPU tuning |
| `ptp4l.service` (`ExecStartPre`) | Aerial install guide / `ptp4l_role.sh` | per PTP interface: link up, `tx_port_ts on`, pause off |
| `lls-c1-links.service` | `setup_pps.sh` (`boot-persist`) | every configured fronthaul interface: link up, `tx_port_ts on`, pause off |

The other NIC settings in the Aerial install guide (`LINK_TYPE_P1/P2`,
`FLEX_PARSER_PROFILE_ENABLE`, `PROG_PARSE_GRAPH`, `ACCURATE_TX_SCHEDULER`,
`REAL_TIME_CLOCK_ENABLE`, `CQE_COMPRESSION`) are `mlxconfig` values in NIC
flash, like this one: set once, kept across reboots.

Check: `sudo scripts/enum_nic_ports.sh` prints the current and next-boot value
per ASIC (`OK`, `PENDING (reboot)`, `OFF`) and a `## hint:` with the fix when
one is not `OK`; without root it reports `unknown`. Manual equivalent:

```bash
for b in 0002:03:00.0 0002:09:00.0 0002:0a:00.0; do
  echo -n "$b: "; sudo mlxconfig -d $b -e q REAL_TIME_CLOCK_ENABLE | awk '/REAL_TIME_CLOCK_ENABLE/{print "current="$(NF-1), "next_boot="$NF}'
done
```

## 4. GP52 1PPS-in / GP72 1PPS-out kernel driver (prerequisite, both nodes)

The TH500 GP52/GP72 PPS kernel driver (module `th500_gp52_gp72_pps`) is
provided separately from this package. Install it, built against the running
kernel, and load it on both nodes before running any setup. These scripts do
not build, install or remove it; `setup_pps.sh` checks that it
is loaded (step `gp52-driver`, `RESULT=FAIL reason=gp52-driver-not-loaded`
otherwise).

The same step sets the driver's static latency parameters, which the module
reads at load. Any parameter that `/etc/modprobe.d/th500_gp52_gp72_pps.conf`
does not set yet gets its calibrated default (`DRV_LATENCY_DEFAULTS` in
`setup_pps.sh`, measured on an MGX TH500 server/client pair with settled PLLB
locks): `capture_latency_ns=209 tsc_cpu_offset_ns=157 output_latency_ns=-6`.
Values already in the file, such as a node's own calibration, are kept. When
the loaded values differ from the file, the step restarts
`th500-gp52-gp72-pps.service` (chrony is already stopped by the clean start).
`--no-driver-params` leaves the parameters and the module untouched.
`calibrate_gp52_gp72.sh` refines them per node ("Calibration" in "Checking
status and time error").

What the scripts use from it:

- `/sys/module/th500_gp52_gp72_pps/parameters/`: `events` (GP52 1PPS input
  count), `output_pulses_armed`, `output_skipped`, `output_last_error` and
  `output_rate_window_intervals` (GP72 1PPS output health);
- the PPS device named `th500-gp52`, which `chrony_gp52.sh` links to
  `/dev/pps-gp52` for chrony;
- GP72 1PPS output enabled. Validated with `enable_output=1 pulse_width_ms=10
  arm_ahead_ms=100 calibration_intervals=4`.

If the driver ships a systemd unit named `th500-gp52-gp72-pps.service`, the
`ts2phc` and links units are ordered after it; without that unit the ordering
has no effect.

**Verify** — wait ~15 s for calibration, then measure 20 s:

```bash
p=/sys/module/th500_gp52_gp72_pps/parameters
e0=$(cat $p/events); a0=$(cat $p/output_pulses_armed); s0=$(cat $p/output_skipped); sleep 20
echo "events=$(( $(cat $p/events)-e0 )) armed=$(( $(cat $p/output_pulses_armed)-a0 )) skipped=$(( $(cat $p/output_skipped)-s0 )) last_error=$(cat $p/output_last_error)"
for d in /sys/class/pps/pps*; do [ "$(cat $d/name)" = th500-gp52 ] && echo "GP52 = /dev/${d##*/}"; done
```

Pass: `events=20 armed=20 skipped=0 last_error=0`. Skips during the first
~4 s are calibration warm-up, not a fault. Counters are cumulative since module
load — judge by delta only.

## 5. Common DPLL path: reference → PLLB → OUT3 → GP52 (both nodes)

Script: [`scripts/dpll_common_path.sh`](scripts/dpll_common_path.sh)

```bash
sudo bash dpll_common_path.sh --role server   # PLLB <- IN3_N (GNSS)
sudo bash dpll_common_path.sh --role client --iface aerial00   # PLLB <- that NIC's 1PPS; also arms its perout
```

The client reference follows `--iface`: the NIC that port belongs to.

On the server, a PLLB that is already locked (`0x44`) with these masks and
priority table is kept: the step only verifies them and prints
`RESULT=PASS ... pllb=kept`. Add `--restart` to force the reprogram and
relock. A client always reprograms and restarts PLLB.

The step stops `dpll-comparator-logger` while it holds the DPLL and starts it
again on exit, if it is enabled. The setup wrappers pass `--no-logger-resume`,
because their later DPLL steps change the comparator inputs and restart it.

| | server | client NIC0 | client NIC1 | client NIC2 |
|---|---|---|---|---|
| PLLB reference | IN3_N (GNSS) | IN0_N | IN0_P | IN1_N |
| PLLB priority (`0x01:0x1c..0x21`) | `0xaa` ×6 | `0x77` ×6 | `0x00` ×6 | `0x88` ×6 |
| Masks `0x02:0xea` / `0xf2` | `0x0d` / `0x07` | `0x0d` / `0x0e` | `0x0c` / `0x0f` | `0x0d` / `0x0d` |

Single-input priority tables are deliberate: fallback slots produce an
"ambiguous priority table" state. IN1_P (GP72) stays unmasked for the optional
comparator. Only masks and the PLLB table are written; PLLA, the comparator and
output configuration are untouched.

Pass: `PLLB=0x44` (allow up to 180 s; ~84 s observed), masks/table match on
re-read, GP52 10 events / 10 s, `RESULT=PASS`.

Rollback: the script prints `ROLLBACK_VALUES`. Factory power-up values observed:
`EA=0x00 F2=0x00 PLLB_PRIO=a7 22 22 22 22 22`.

Validated: server **[DONE]** · client NIC0/NIC1/NIC2 **[DONE]** (PLLB `0x44`
after ~84–92 s)

## 6. Chrony on GP52 (both nodes) [DONE]

Script: [`scripts/chrony_gp52.sh`](scripts/chrony_gp52.sh). chrony is the only
writer of CLOCK_REALTIME on both nodes.

- Stops/disables `phc2sys` first (installing chrony starts chronyd at once);
  `ts2phc` keeps running: it writes the NIC PHC, not CLOCK_REALTIME.
- udev rule `99-pps-gp52.rules` → stable `/dev/pps-gp52` (PPS numbers are not stable across boots).
- `/etc/chrony/conf.d/mgx-gp52.conf`:
  `refclock PPS /dev/pps-gp52 refid GP52 poll 0 precision 1e-7 prefer trust`
  (NTP pool in `chrony.conf` only labels the second; `trust` prevents falseticker rejection).

Pass: `#* GP52` selected (~75 s after start), Stratum 1, GP72 `skipped=0`.
Observed after convergence: server RMS 4 ns; client RMS 7 ns.

## 7. Server LLS-C1 DPLL profile (server only) [DONE]

Script: [`scripts/dpll_lls_c1_server.sh`](scripts/dpll_lls_c1_server.sh) — three verified stages:

| Stage | Write | Verify |
|---|---|---|
| A | masks `EA=0x0f F2=0x07` (`EA=0x0d`, IN1_P open, is kept when already set, as `dpll_common_path.sh --role server` leaves it); page `0x0B` 0.1 mHz PLLB profile (`10..15=8d 6f 6d 8d 6f 8a`, `23=10`, `2e=b6`, `4f=2f`, full reload `0x0f=0x10`,`0x40`) | full 20-byte readback, PLLB `0x44`, masks re-read |
| B | IntSync route `0x00:0x40=0x4f` | readback, PLLB `0x44` |
| C | PLLB IntSync generator `0x1b:0x51/0x54/0x55=04/02/28` | readback, PLLB/PLLC `0x44` |

The script refuses to write unless page `0x0B` is either the factory 20 mHz
baseline (`86 2c a7 86 2c 63`, `23=13`, `2e=a6`, `4f=37`) or already the target.
Rollback: re-apply the printed baseline with the same protected reload.
**The 0.1 mHz loop settles ~26 min first-order, 1–2 h fully — lock ≠ settled.**

`--loop 1m` writes SiTime's LLC1 GNSS recommendation instead (`10..15=aa 4c 8a
aa 4c a7`, `23=10`, `2e=b5`, `4f=2f`, `47=85`: phase-hop fast lock off).
`stop_all.sh` accepts either profile for its partial reset.

Open issue (both profiles; also seen with the 20 mHz baseline): after a relock
from holdover, PLLB keeps a 0.2–2 ppb frequency error that its loop does not
remove. The phase walks linearly to the PLLB phase loss-of-lock limit
(~250–300 ns), PLLB drops to holdover for a few seconds, re-acquires with a
phase step of up to ~370 ns, and repeats until one re-acquisition lands close
to the GNSS frequency (observed: 3 cycles in 35 min on 1 mHz; 10 cycles over
~1.5 h on 0.1 mHz). The 300 s wait-to-restore (§9, §11) keeps clients on
EEC1 / clockClass 7 across cycles that come back within 5 min (observed: 13
PLLB lock losses in 80 min seen by clients as 3 EEC1 periods); a lock that
holds 5 min and then walks off still costs one PRC → EEC1 → PRC round trip.
Neither a PLLB restart (`0x05`) nor a profile reload (`0x0F`) clears the
error; so far only a power cycle has. Clearing fast-lock on loss of lock (`0x1F` bit 5) or phase-hop fast
lock (`0x47` bit 7) does not change it, nor does a 6× stronger integral path
(`0x12=0x63`) or enabling DLPF phase-error correction (`0x19` bit 1 = 0;
better in 3 forced relocks, not in a real GNSS loss). PLLB's own phase
detector sees the walk (signal-path debug tap `0x0B:0xB3=0x45`, `0xB4=0x80`,
data `0xB5..0xB9`, ~8 codes/ns), so the loop measures the error but does not
act on it. To reproduce without touching the receiver, set and clear
`force_holdover` (page `0x0B` reg `0x6F` bit 4, read-modify-write) for 2 min.

## 8. Server NIC PHCs from GNSS: ts2phc (server only) [DONE]

Script: [`scripts/ts2phc_server.sh`](scripts/ts2phc_server.sh) → persistent
`ts2phc-lls-c1.service`, config `/etc/linuxptp/ts2phc-lls-c1.conf`:
`-s nmea` from the GNSS serial port + DPLL 1PPS on each NIC's EXTTS pin 0.
ts2phc is the only writer of each disciplined NIC PHC.

For multi-NIC, pass a list (`ts2phc_server.sh "aerial00 eno3np0 eno11np0"`): the
single instance gets one `[iface]` section per NIC and one `-c` per NIC, each
NIC phase-aligned from its own 1PPS (channel 0 / pin 0 on its own PHC). The PHC
each interface lands on is resolved at runtime, not assumed (see
[§14](#14-multi-nic-3-cx8-asics)).

- Requires a **current leap-seconds file** — `ts2phc -s nmea` refuses to lock on an
  expired one (stock files expired 2025-12-28). The script checks expiry.
- Owns the GNSS serial port: do not read the port while it runs.

Pass: `s2` (or `s3` with holdover) every second, offset converged to ~1 ns
within 5 s, `mlx5_pps0=1 0`.

### 8.1 ts2phc holdover on GNSS time-of-day loss (optional, ts2phc 4.4+)

`ts2phc` needs both inputs: the NMEA `RMC` sentence labels the second, the
DPLL 1PPS gives the edge. When the receiver loses its fix (`RMC` status `V`) or
stops sending, linuxptp 4.0 (Ubuntu 24.04) stops steering the PHCs, and they
coast on the NIC clock while system time keeps following the DPLL 1PPS.
`ts2phc.holdover` (linuxptp 4.4) keeps steering each PHC from its 1PPS, the
second rounded from the PHC itself, as long as that PHC's servo was stable
(`s3`).

- [`scripts/install_ts2phc.sh`](scripts/install_ts2phc.sh) builds `ts2phc` alone
  from the upstream linuxptp tag (default `v4.4`; needs git, make, gcc) and
  installs it as `/usr/local/sbin/ts2phc`. The packaged `ptp4l`, `phc2sys` and
  `pmc` stay. `--uninstall` removes it.
- `ts2phc_server.sh` then uses `/usr/local/sbin/ts2phc` and adds to `[global]`:
  `ts2phc.holdover 3600` (`TS2PHC_HOLDOVER=<s>`; `0` disables),
  `servo_offset_threshold 100` and `servo_num_offset_values 10`. Holdover lines
  end with `holdover`; `lost holdover lock` means that PHC is no longer steered.
  `status.sh` prints the binary and the holdover setting and warns while NMEA is
  lost.

```bash
sudo ./install_ts2phc.sh
sudo ./ts2phc_server.sh && sudo ./ptp4l_role.sh --role server   # or re-run setup_pps.sh --role server
```

`ts2phc_server.sh` stops and disables `ptp4l` before it starts; after a FAIL,
bring the grandmaster back with `sudo ./ptp4l_role.sh --role server` (or
`sudo systemctl enable --now ptp4l`), not a bare `systemctl start`, which
leaves it disabled at boot.

Test: [`scripts/ts2phc_holdover_test.sh`](scripts/ts2phc_holdover_test.sh)
emulates the loss with [`scripts/nmea_relay.py`](scripts/nmea_relay.py): for
the run, `ts2phc` reads the receiver through a pseudo-terminal that forwards
the sentences, rewrites `RMC` to status `V` (`--nmea nofix`) or drops everything
(`--nmea silent`). The reference is `CLOCK_REALTIME − PHC` per NIC once a
second: system time follows GP52 ← PLLB and the PHCs follow the same PLLB 1PPS,
so the value stays at its baseline while `ts2phc` holds over. Pass: no
`lost holdover lock`, `holdover` lines for ≥ 90 % of the loss, drift within
`--limit` (100 ns), and NMEA lines again within 30 s of recovery.
`--no-holdover` is a reference run with `ts2phc.holdover 0`; it has no pass
criterion and prints `RESULT=INFO`. On exit the
runtime override of `ts2phc-lls-c1` is removed and the unit restarted.
Both tests use system time as the reference, so they refuse to start, and abort
mid-run (`reason=chronyd-not-running` or `phc2sys-writing-CLOCK_REALTIME`), when
anything other than `chronyd` on GP52 writes `CLOCK_REALTIME`, e.g. another user
switching the node to `phc2sys` for a cuBB run. Rerun when the node is idle.

```bash
sudo ./ts2phc_holdover_test.sh --nmea nofix --loss 10
sudo ./ts2phc_holdover_test.sh --nmea silent --baseline 5 --loss 30 --recover 10
```

## 9. ptp4l server / client (both nodes) [DONE]

Script: [`scripts/ptp4l_role.sh`](scripts/ptp4l_role.sh) `--role server|client`;
edits `/etc/ptp.conf` (used by the stock `ptp4l.service`), prints prior values.
A single ptp4l instance spans all fronthaul NICs: with more than one `--iface`
it sets `boundary_clock_jbod 1` and appends a `[iface]` section per NIC (the
primary section's body is the template), so one process masters/slaves a port on
each NIC's own PHC. Only interfaces that are operationally up are required to
reach MASTER/SLAVE; a listed-but-down secondary link is reported, not failed.

| Key | server | client |
|---|---|---|
| `serverOnly` | 1 | 0 |
| `clientOnly` | 0 | 1 |
| `delayAsymmetry` | 0 | 0 (calibrate separately) |
| `clockClass` / `clockAccuracy` | 248 / 0xfe in the config; set at run time, below | — |

Domain 24, L2, E2E (from the existing config). On the client the script also
disables any ts2phc/phc2sys so ptp4l is the only writer of its PHC.

**Server clockClass.** On the server the script also installs
`lls-c1-clockclass.service`
([`scripts/ptp_clock_class.py`](scripts/ptp_clock_class.py)). It reads the
DPLL once a second, with the same verdict as the ESMC sender (LLS-C1 server
profile, PLLB and PLLC locked), and sets ptp4l's `GRANDMASTER_SETTINGS_NP`
through `pmc`. Clients therefore see GNSS loss and recovery in the Announce
messages, with or without SyncE:

| State | `clockClass` | `clockAccuracy` | time / freq traceable | `timeSource` |
|---|---|---|---|---|
| locked for 10 s (`--hold-s`, first lock since boot) or 300 s (`--wtr-s`, after a loss or a daemon restart, e.g. a setup re-run) | 6 | 0x21 (100 ns) | 1 / 1 | 0x20 GNSS |
| holdover, < 1 h (`--holdover-s`), including the wait-to-restore | 7 | 0xfe | 1 / 1 | 0xa0 |
| holdover, ≥ 1 h | 160 | 0xfe | 0 / 0 | 0xa0 |
| not locked since the daemon started | 248 | 0xfe | 0 / 0 | 0xa0 |

The wait-to-restore (G.781 practice, 5 min) keeps class 7 after GNSS
returns until PLLB has stayed locked for 300 s, so a relock that walks off and
loses lock again (§7) does not flap the class; a loss within the 300 s restarts
it. Both daemons use the same rule. A ptp4l restart reverts to the config value (248), and the daemon
re-applies the class within 10 s; a daemon restart starts with the 10 s hold. Check it with
`sudo python3 /usr/local/lib/lls-c1-clockclass/ptp_clock_class.py --status`.
On both roles in PPS mode, `status.sh` reports the grandmaster `clockClass`
(the server's own, the client's from Announce) and warns when it is not 6.

Pass: server `MASTER`; client `SLAVE` to the server's identity. Observed: client
rms → single-digit ns within seconds, `master_offset 0`. `meanPathDelay`
reads about −114 ns on the 0.5 m 400G DAC (−46/−66 ns on 25G): a CX8 hardware
timestamp bias that cancels between two identical boards but must be calibrated
(`delayAsymmetry` / ingress-egress latency) against a third-party O-RU. After the first PTP step the client PLLB re-locks to the primary NIC's
1PPS. On the client `setup_pps.sh` runs ptp4l before `dpll_common_path.sh`, so
the perout is armed only after the PHC has stepped onto the server time.
`setup_pps.sh` waits for that recovery — PLLB `0x44`, a fresh GP52 count, and
a synchronized chrony leap status — before it reports PASS.

## 10. Optional: cross-node 1PPS phase comparator over SMA [DONE]

Measurement only; the timing chain does not depend on it. Cable the server
OUT9 into the client IN2_P. `comparator_setup.sh` runs on the client. It
refuses a server whose PLLB mask is still the GNSS value (`F2=0x07`), because
that mask is shared and the comparator value would drop IN3_N. A qualified
IN2_P on the client proves the cable direction.

- Setup (client receiver): [`scripts/comparator_setup.sh`](scripts/comparator_setup.sh) —
  opens IN2_P next to the client PLLB reference, PLLA priority `0x22`×6 (IN2_P
  primary), PLLA external ZDB feedback on that reference (`0x0a:1e`), TDC
  (`1f=0xb8, 2b=0x76`), OUT11 dummy output, PLLA restart. The reference is
  read from the current client masks, and F2 is left as is, so PLLB stays on it:

  | Reference | Comparator `EA` / `F2` | `0x0a:1e` |
  |---|---|---|
  | IN0_N (NIC0) | `0x0b` / `0x0e` | `0x07` |
  | IN0_P (NIC1) | `0x0a` / `0x0f` | `0x00` |
  | IN1_N (NIC2) | `0x0b` / `0x0d` | `0x08` |

  The script refuses `F2=0x07` (server GNSS on IN3_N): that mask is global and
  writing the comparator value would disconnect GNSS. PLLB's priority table is
  not rewritten.
- Logger: [`scripts/dpll_comparator_logger.sh`](scripts/dpll_comparator_logger.sh)
  as `dpll-comparator-logger.service` → `/var/log/dpll-comparator/samples.csv`
  (`utc,unix,code,phase_ns,branch,plla,pllb,hold,lock`). `branch=half` rows are the
  opposite-half-cycle latch — never average them with `branch=true`. The logger
  takes `/run/dpll-i2c.lock` for each sample (about 0.1 s) and releases it in
  between, so `lls-c1-esmc` keeps its once-a-second DPLL read (QL stays PRC).
  DPLL configuration scripts stop it (`pps_dpll_lock`);
  `gp72_comparator.sh --setup`/`--measure` start it again if the service is
  enabled.
- Sender: OUT9 enabled (`0x00:0x24` bit1) and not Hi-Z (`0x03:0xf5=0x00`).

Observed first result: server 1PPS − client 1PPS ≈ **+15 ns** (+13.4…+16.9 ns,
15 samples, uncalibrated: includes cable and board path delay). PLLA may report
`0x40` or remain at `0x42`; for `0x42`, setup requires locked PLLB, qualified
inputs, and the logger must then show changing TDC samples.
It was logged as −15 ns before the TDC sign fix ("Calibration", above).

### 10.1 GP72 vs GNSS comparator and emulated GNSS loss (server)

Measurement only, on the server; no cable is needed. `setup_pps.sh --role server`
sets it up by default (`--no-comparator` skips it) and runs the comparator
logger as `dpll-comparator-logger.service`. `status.sh` shows the latest
GP72 − GNSS sample in its time error and jitter section and the 30-minute wander in its
settled section. On the server PLLA has no other
job, and the NIC 1PPS outputs and GP52 stay on PLLB. PLLA/TDC compares the
Grace GP72 1PPS output (looped back into IN1_P) against the GNSS 1PPS (IN3_N):

```
GNSS ─> IN3_N ─> PLLB ─> OUT3 ─> GP52 ─> chrony ─> CLOCK_REALTIME ─> GP72 ─> IN1_P
          └──────────── PLLA/TDC: phase_ns = GP72 − GNSS ────────────────────┘
```

`phase_ns` is the time error of the CPU clock at a hardware pin, against the
GNSS source. With the GP52 path calibrated ("Calibration", above) the mean is
the PLLB output phase vs the GNSS input, which can change from one PLLB lock to
the next; read the std/drift as performance.

- [`scripts/gp72_comparator.sh`](scripts/gp72_comparator.sh)
  `--status | --read | --setup | --measure SEC | --off`. `--setup` waits up to
  300 s for PLLB `0x44`, opens IN1_P
  (clears `EA` bit 1; after `dpll_common_path.sh --role server` it is already
  `0x0d`, so no change; `F2` stays `0x07`), sets PLLA priority `0x11`×6 (IN1_P),
  TDC feedback on IN3_N (`0x0a:1e=0x0a, 1f=0xb8, 2b=0x76`) and the OUT11 dummy
  output, then restarts PLLA. PLLB is not touched: its table lists only IN3_N.
  The prior values are saved in `/run/lls-c1-gp72-comparator.state` and
  `--off` restores them. `--read` prints one sample in ns, or `inactive`,
  `busy` (the DPLL I2C lock is held by another DPLL tool),
  `unlocked`, `torn` or `half`. `--measure` runs `dpll_comparator_logger.sh`
  for SEC seconds and summarizes with `analyze_comparator.sh` (it stops the
  logger service for the run and starts it again afterwards).
- [`scripts/gnss_receiver_loss_test.sh`](scripts/gnss_receiver_loss_test.sh)
  `--gnss-only-verified [--baseline SEC] [--degraded SEC] [--recover SEC]`
  exercises the receiver-side loss path without forcing DPLL holdover or
  stopping `ts2phc`. It verifies that `ts2phc` is the sole receiver UART owner,
  opens a separate write-only descriptor, sends a UBX degradation preset, and
  always attempts the restore preset before closing the descriptor. The DPLL
  must enter holdover automatically and return to `0x44`. The method cannot
  read the receiver's UBX ACK because `ts2phc` remains the UART reader; DPLL
  holdover/re-lock and the GP72 phase trace provide the end-to-end verdict.
  When the running ts2phc is 4.4 or later, the same run passively requires all
  configured PHCs to start in `s3`, samples `CLOCK_REALTIME − PHC` without
  restarting ts2phc, and checks ≤100 ns degradation drift, `holdover` journal
  lines, no `lost holdover lock`, and normal NMEA steering within 30 s after
  restore. A running ts2phc older than 4.4 prints a warning and skips only these
  PHC checks; the DPLL/GP72 recovery verdict still applies.
  A run fails when the locked recovery slope exceeds `--slope-limit`
  (default 1 ns/min), exposing a relock walk even while PLLB reports `0x44`;
  recovery must end locked and provide one uninterrupted locked window after
  the last lock loss. The slope excludes the first 5 minutes of that window
  and requires at least 10 subsequent minutes with at least 75% one-second
  sample coverage, so sparse observations or an interrupted acquisition
  cannot produce a false PASS.
  Results default to
  `/var/log/dpll-comparator/gnss_receiver_<date_time>_<pid>.csv`.

```bash
sudo ./gp72_comparator.sh --setup               # only after setup_pps.sh --no-comparator
sudo ./gp72_comparator.sh --measure 3600        # GP72 accuracy, locked to GNSS
sudo ./gnss_receiver_loss_test.sh --gnss-only-verified  # automatic holdover
sudo ./gp72_comparator.sh --off                 # only to remove the comparator
```

The receiver-side test is the supported end-to-end GNSS-loss method. It also
exercises the DPLL state consumed by `lls-c1-esmc` (SyncE QL) and
`lls-c1-clockclass` (PTP `clockClass`). Coordinate it on shared setups because
server time and every PTP client follow the holdover source during the loss.

Validated on the three-PHC server with ts2phc 4.4, without restarting ts2phc:
maximum PHC drift from baseline during degradation was 28.9 / 28.4 / 27.8 ns,
with 120 holdover samples and no lost-holdover event on each PHC. Normal NMEA
steering resumed in 2.9 s, PLLB first returned to `0x44` in 95.04 s, and the
13.4-minute post-settle recovery slope was +0.067 ns/min. The result was PASS
without a power cycle or sustained relock walk.

## 11. Optional: SyncE (`--with-synce`)

SyncE is opt-in in both wrappers: `setup_pps.sh --with-synce` and
`setup_legacy.sh --with-synce`. Both call one script for either role,
[`scripts/synce_role.sh`](scripts/synce_role.sh), which can also run on its own
(server first):

```bash
sudo ./synce_role.sh --role server [--iface LIST]    # lls-c1-esmc.service, default: every detected NIC
sudo ./synce_role.sh --role client [--iface IFACE]   # synced container, default aerial00 (must be NIC0)
sudo ./synce_role.sh --role server|client --uninstall   # omit --role to remove both
```

Each role removes the other role's piece first. The two roles use different tools.

### Server: ESMC on every NIC

`synce_role.sh --role server` installs the daemon
[`scripts/esmc_server.py`](scripts/esmc_server.py) as `lls-c1-esmc.service`.

The server transmits SyncE on every board NIC without any servo: all three CX8s
take their reference from the SiT95316 PLLC output, so once the DPLL server
profile has PLLB on GNSS (`dpll_common_path.sh --role server` +
`dpll_lls_c1_server.sh`), every NIC's line rate is GNSS-traceable. What is left
is to tell the clients, which the daemon does by sending ESMC (ITU-T G.8264,
1 PDU/s, `--interval` 0.1–1 s, extended QL TLV) on every listed interface. NIC1/NIC2 accept these
host-sent frames like NIC0; no SyncE firmware capability is needed to send them.

| DPLL state (read over I²C each second) | QL / enhanced QL sent |
|---|---|
| server profile intact (`PLLB_PRIO=aa×6`, `F2=0x07`, IntSync route `0x4f`) and PLLB + PLLC locked continuously for 10 s (`--hold-s`, first lock since boot) or 300 s (`--wtr-s`, wait-to-restore after a loss or a daemon restart, e.g. a setup re-run) | `PRC` (0x2) / `PRTC` (0x20) |
| anything else (unlocked, factory or client profile, I²C unreadable for 5 s, wait-to-restore running) | `EEC1` (0xB) / none (0xFF); `--ql-unlocked DNU` to send 0xF instead |

Downgrades take effect immediately and each change is sent as an event PDU.
The wait-to-restore keeps a relock that is lost again within 5 min (§7) from
flapping the clients between PRC and EEC1. The QL being sent is kept in
`/run/lls-c1-esmc.state`; `status.sh` reports it next to the verdict.
The clock ID is the EUI-64 of the first interface's MAC. The daemon takes the
shared `/run/dpll-i2c.lock` for each read and never writes a DPLL register.
`synced` is not run on the server, which removes the start-up race where a free-running
server selected its own client.

It also checks each interface whose link is up for outgoing ESMC frames
(`tcpdump -Q out ether proto 0x8809`); interfaces with link down only produce a warning.
The unit is enabled, so it persists across reboot; after a power cycle it sends
`EEC1` until the DPLL server profile is re-applied. `python3
/usr/local/lib/lls-c1-esmc/esmc_server.py --status` prints the current DPLL
verdict (without the hold / wait-to-restore time).

### Client: synced tracking on NIC0

`synce_role.sh --role client` runs **only** `/usr/bin/synced` from the DOCA Firefly image (never its default
entrypoint, which can start another ptp4l), pinned by digest:

```
nvcr.io/nvidia/doca/doca_firefly@sha256:cf348907d46a7aa2016fc26ea3599f499e5c35cb7ed86b5d3b34c40d3687a320   (synced v1.6.2, arm64)
```

`synced` (default backend) steers the CX8 SyncE controller: the NIC measures its RX
recovered clock internally and pulls the board oscillator that feeds all three
NICs. **Only NIC0 has the controller** on this board: NIC1/NIC2 run the same
firmware but reject the SyncE registers (`MSECQ` read fails, no `mlx5_dpll` pin),
because one oscillator can only have one owner. `synce_role.sh` checks `MSECQ`
first and fails with `nic-has-no-synce-controller` on NIC1/NIC2.
`setup_pps.sh`/`setup_legacy.sh` run the same check before they change anything.
A client can therefore follow SyncE only through a link on its NIC0. Tracking moves the
whole board frequency, so NIC1/NIC2 follow too.

Config `/etc/synced/synced.conf`: `ql_minimum=EEC1`, one `[IFACE]` section.
Expected: TRACKING on the link, no state transitions over 60 s, ESMC sent back
`0x0f` DNU. Container: `--network host --privileged --restart no
-v /etc/synced:/etc/synced:ro` (not persistent; see §12).

Observed: the client tracks the host ESMC sender (`QL_PRTC`, TRACKING, no
transitions), in both PPS and legacy mode. With an earlier `synced` server
(≈3 min): CX8 `locked`, `master_offset` 0–2 ns, comparator −14.79 → −14.86 ns
(no phase impact). Long-window stability is not yet characterised.

### Legacy mode

`setup_legacy.sh --with-synce` adds the same two pieces to legacy PTP:

- **server:** before `ptp4l` starts, it applies the DPLL GNSS server profile
  (needs the GNSS antenna and the GP52 driver loaded), so the grandmaster PHC
  never sees a frequency change once clients are locked; after `phc2sys`
  converges, it installs `lls-c1-esmc` on every `--iface`. Time still comes
  from the free-running seeded PHC; only the frequency becomes GNSS-traceable.
- **client:** after `phc2sys` converges, it runs `synce_role.sh --role client`
  on the primary interface, which must be NIC0.

Without `--with-synce`, both wrappers remove any SyncE left from a previous
run: the `synce` container and `lls-c1-esmc.service`.

Rollback: `synce_role.sh --role server --uninstall` (server),
`synce_role.sh --role client --uninstall` (client).

## 12. Persistence across reboot, and uninstall

`sudo ./stop_all.sh` disables everything below at once; `sudo ./uninstall_all.sh
--yes` removes it all. The per-component commands are:

| Component | Persistent? | How | Uninstall |
|---|---|---|---|
| chrony on GP52 | yes | `chrony.service` enabled; conf `/etc/chrony/conf.d/mgx-gp52.conf`; udev `/etc/udev/rules.d/99-pps-gp52.rules` | `systemctl disable --now chrony; rm /etc/chrony/conf.d/mgx-gp52.conf /etc/udev/rules.d/99-pps-gp52.rules; udevadm control --reload` |
| ts2phc (server) | yes | `ts2phc-lls-c1.service` enabled; conf `/etc/linuxptp/ts2phc-lls-c1.conf` | `systemctl disable --now ts2phc-lls-c1; rm /etc/systemd/system/ts2phc-lls-c1.service /etc/linuxptp/ts2phc-lls-c1.conf; systemctl daemon-reload` |
| ptp4l role | yes | stock `ptp4l.service` enabled; keys in `/etc/ptp.conf` | restore the `PRIOR:` values the script printed; `systemctl restart ptp4l` |
| Legacy server secondary PHCs | yes | `phc2sys-lls-c1-nics.service` (written by `setup_legacy.sh --role server` when more than one NIC) | `setup_pps.sh` removes it; or `systemctl disable --now phc2sys-lls-c1-nics; rm /etc/systemd/system/phc2sys-lls-c1-nics.service` |
| Comparator logger (optional) | yes | `dpll-comparator-logger.service` enabled | `systemctl disable --now dpll-comparator-logger; rm /etc/systemd/system/dpll-comparator-logger.service /usr/local/sbin/dpll-comparator-logger; systemctl daemon-reload` (data in `/var/log/dpll-comparator/`) |
| PTP clockClass (server) | yes | `lls-c1-clockclass.service` enabled; daemon in `/usr/local/lib/lls-c1-clockclass/`; advertises 248 until the DPLL profile is re-applied | `ptp4l_role.sh --role client` removes it; or `systemctl disable --now lls-c1-clockclass; rm -r /etc/systemd/system/lls-c1-clockclass.service /usr/local/lib/lls-c1-clockclass; systemctl daemon-reload` |
| SyncE server (ESMC sender) | yes | `lls-c1-esmc.service` enabled; daemon in `/usr/local/lib/lls-c1-esmc/`; sends EEC1 until the DPLL profile is re-applied | `synce_role.sh --role server --uninstall` |
| synced (SyncE client) | **no** (`--restart no`, deliberate during validation) | for boot persistence use `docker update --restart unless-stopped synce` once validated | `synce_role.sh --role client --uninstall` |
| NIC clock mode `REAL_TIME_CLOCK_ENABLE=1` | **yes** — NIC flash, one-time per board | `mlxconfig` in the `nic-clock-mode` step (§3); applies at the next reboot | not needed; `mlxconfig -y -d <pci> set REAL_TIME_CLOCK_ENABLE=0` + reboot (§3) |
| **SiT95316 DPLL registers** (§5, §7, comparator) | **no** — volatile, lost on power cycle | re-run `setup_pps.sh`, server first, then client | re-apply the `ROLLBACK` values each script prints, or power-cycle (factory: `EA=0x00 F2=0x00 PLLB_PRIO=a7 22 22 22 22 22`, 20 mHz profile) |
| Fronthaul links up (SFP ports boot admin-down) | yes | `lls-c1-links.service` ([`scripts/lls_c1_boot.sh`](scripts/lls_c1_boot.sh)), installed by the last step of `setup_pps.sh` (skip with `--no-persist`); runs before `ptp4l` and `ts2phc` | `lls_c1_boot.sh uninstall` (`stop_all.sh` disables it) |

**The DPLL configuration is deliberately not re-applied at boot.** The client
DPLL step must run after the server is fully configured: the client arms its
NIC 1PPS perout only once its PHC follows a server PHC that ts2phc has put on
TAI, because a later 37 s PHC step under an armed perout can stall the NIC 1PPS
output. When both nodes reboot, their boot order cannot be controlled, so after
a power cycle re-run `setup_pps.sh` on the server, then on the client.

## 13. Known pitfalls

- `0xea`/`0xf2` mask registers are write-protected: unlock with
  `<page>:0xbd=0xc3`, restore `0x00`. A plain write reads back correctly then
  silently reverts.
- DPLL priority tables must be changed with the full
  force-holdover → PROGRAM → write → apply → release sequence; a bare-write
  readback is not proof the active table changed.
- PLLA status `0x60`/`0x70` = locked with inputs offset; `0x40` = locked with
  the two compared inputs nearly coincident. The passive client comparator may
  remain at `0x42` with valid changing TDC data and locked PLLB; `0x62`/`0x63`
  are unusable holdover states and `0x63` is frozen. Judge liveness by
  sample-to-sample code variation, never by the status byte
  alone.
- Comparator samples can alternate between the true phase and the opposite
  half-cycle (~500.27 ms) — separate the branches, never average them.
- Stopping a service is not disabling it; an apt install can restart it.
- Only one servo may own `CLOCK_REALTIME`: chrony and a PHC→system phc2sys
  must never run together.

## 14. Multi-NIC (3× CX8 ASICs)

The single-NIC path above extends to several ConnectX-8 ASICs, each driving its
own O-RU fronthaul link. The server drives every NIC; a client follows one.

**NIC detection.** The scripts detect the board CX8s present (PCI `0002:03`,
`0002:09`, `0002:0a` = NIC0..2, N = 1..3) and pick one port per NIC: its
lowest-numbered port with carrier, else its first port (admin-down SFP ports
report no carrier, so a freshly booted node gets `.0`). `--iface` takes
interface names only (e.g. `aerial00`, `eno3np0`, `eno11np0`); run
`ip -br link` to see them.

| Role | Default `--iface` | Explicit `--iface` |
|---|---|---|
| server | every detected NIC, NIC0 first (primary) | any list; first = primary |
| client | `aerial00` (NIC0) | exactly **one** interface; more is rejected |

This applies to `setup_pps.sh`, `setup_legacy.sh`, `ts2phc_server.sh`,
`ptp4l_role.sh`, `synce_role.sh`, `dpll_common_path.sh` and `test_b2b_ptp.sh`.

```bash
sudo ./setup_pps.sh --role server                 # ts2phc/ptp4l(/SyncE) on all detected NICs
sudo ./setup_pps.sh --role server --iface aerial00,eno11np0
sudo ./setup_pps.sh --role client                 # aerial00
sudo ./setup_pps.sh --role client --iface eno3np0   # a NIC1 port
```

**Primary vs secondary (server).** Only the primary NIC closes the board SiT95316 loop.
Each CX8 has its own 1PPS back-path into the DPLL (NIC0 `IN0_N`, NIC1 `IN0_P`,
NIC2 `IN1_N`), so any of the three can be the client's NIC. On the client its 1PPS
feeds `INx → PLLB → OUT3 → GP52 → chrony → CLOCK_REALTIME`, and it carries the
DPLL perout (a perout left on a previously chosen NIC is released) and the legacy
`phc2sys` fallback. On the server, secondary NICs never touch the DPLL: in PPS
mode `ts2phc` disciplines each NIC's PHC from its own DPLL 1PPS; in legacy mode
`phc2sys-lls-c1-nics.service` slaves each secondary PHC to the primary PHC
(offset 0; observed within ±10 ns). The server sends SyncE on every NIC;
a client tracks SyncE only on NIC0.

**Per-app instance count:**

| App | Instances | How |
|---|---|---|
| `ts2phc` | **1** | one `[iface]` section + one `-c` per NIC; each NIC locks its own DPLL 1PPS EXTTS |
| `ptp4l` | **1** | `boundary_clock_jbod 1` + one `[iface]` section per NIC; masters/slaves a port on each PHC |
| `esmc_server.py` (SyncE server) | **1** | one raw socket per NIC; every NIC already transmits the shared GNSS-locked reference |
| `synced` (SyncE client) | **1** | **NIC0 only** — NIC1/NIC2 receive the shared 156.25 MHz reference but lack NIC0's SyncE oscillator control |

**PHC is resolved per interface, never assumed.** With
`REAL_TIME_CLOCK_ENABLE=1` (§3) every PF of an ASIC shares one PHC. The
observed layout is:

| ASIC | PCI | Ports | PHC |
|---|---|---|---|
| CX8-0 | `0002:03:00` | `aerial00`, `aerial01` | `/dev/ptp0` |
| CX8-1 | `0002:09:00` | `eno3np0` … `eno10np7` | `/dev/ptp1` |
| CX8-2 | `0002:0a:00` | `eno11np0` … `eno18np7` | `/dev/ptp2` |

With the mode disabled, each NIC1/NIC2 PF enumerates its *own* PHC (8 PFs per
NIC: 16 PHCs, `ptp1` … `ptp16`, 17 with NIC0's `ptp0`), and the 16-entry kernel
PPS table can fill before the GP52 driver loads; `setup_pps.sh` therefore enables the mode first (§3). The PHC index also
depends on probe order, so run `sudo scripts/enum_nic_ports.sh` to list the PPS
slots, the PHC each port lands on and each ASIC's `REAL_TIME_CLOCK_ENABLE`
state. Every script resolves
`interface → /dev/ptpN` with `ethtool -T` at runtime.

**Design notes (from hardware-team review):**

- Each NIC can lock the DPLL 1PPS on its own EXTTS via its own `ts2phc` — no
  per-NIC 1PPS fan-out blocker, and no `phc2sys` ToD-copy fallback is needed.
- A single `ptp4l` with `boundary_clock_jbod` is sufficient; separate per-NIC
  instances are not required.
- SyncE oscillator control is a NIC0-only capability on this board; NIC1/NIC2
  are frequency-fed by the distributed 156.25 MHz reference instead.

**Dry run.** Set `DRYRUN=1` on `ts2phc_server.sh`, `ptp4l_role.sh`, or
`setup_pps.sh` to resolve the interface list and print the generated configs
(ptp4l edits a throwaway copy of `/etc/ptp.conf`) without stopping any writer,
touching the DPLL, or restarting a service.

### Back-to-back PTP test without RUs

To validate NIC1/NIC2 before any O-RU is cabled, loop one port of each NIC
directly between the two hosts and use
[`scripts/test_b2b_ptp.sh`](scripts/test_b2b_ptp.sh). The client slaves to
one NIC at a time and measures the recovered offset. Two depths:

- **PTP only** (default): the server is a **free-running grandmaster** over all
  listed NICs (no GNSS/ts2phc/DPLL needed — this isolates the PTP transport +
  HW-timestamp path); the client reconfigures ptp4l only.
- **Full PPS chain** (`--pps`): the server runs `setup_pps.sh --role server`
  over all NICs; for each tested NIC the client runs `setup_pps.sh --role
  client --iface <nic>`, so that NIC's 1PPS becomes the PLLB reference, and the
  test also requires chrony to select GP52.

```bash
# server = one GM over all NICs under test
sudo ./test_b2b_ptp.sh --role server --pps --iface "aerial00 eno3np0 eno11np0"

# client: pick ONE NIC as the clock input, or --cycle to test each in turn
sudo ./test_b2b_ptp.sh --role client --iface eno3np0
sudo ./test_b2b_ptp.sh --role client --pps --cycle "aerial00 eno3np0 eno11np0"
```

Validated with `--pps` on all three NICs (60 s window after a 30 s settle,
25G optical links for NIC1/NIC2):

| Client NIC | DPLL input | ptp4l \|offset\| max / rms | chrony |
|---|---|---|---|
| NIC0 `aerial00` | IN0_N | 4 ns / 1.9 ns | `#* GP52` |
| NIC1 `eno3np0` | IN0_P | 15 ns / 6.0 ns | `#* GP52` |
| NIC2 `eno11np0` | IN1_N | 15 ns / 5.8 ns | `#* GP52` |

The interface names are **per host** (the cabled port on that host). Picking one
NIC at a time is deliberate: three back-to-back links to one grandmaster under a
single `clientOnly` jbod instance would leave all but one port PASSIVE.
`ptp4l_role.sh` brings each listed interface up, enables `tx_port_ts`, and
prunes stale `[iface]` sections, so the chosen NIC yields a clean single-port
config.

Scope limits of this test:

- Without `--pps` the client leaves the board DPLL, GP52, and chrony untouched,
  so it validates `ptp4l` SLAVE + PHC recovery, **not** the chain to
  `CLOCK_REALTIME`.
- SyncE on NIC1/NIC2 can only send ESMC/QL (server side); a client cannot
  track SyncE through them (NIC0-only oscillator control).
- Use a symmetric SFP DAC of a speed both ends negotiate; confirm with
  `ethtool` once the link is up.
