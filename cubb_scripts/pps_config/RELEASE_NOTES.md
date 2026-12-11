# LLS-C1 timing package (`pps_config`) — release notes

Release date: 2026-12-02. Platform: MGX ARC-Pro (Grace TH500, board DPLL,
CX8 NICs), Ubuntu. Full user guide: [README.md](README.md).

## What it delivers

Scripts that configure, check and test O-RAN LLS-C1 timing on a two-node
setup: a GNSS-connected server and a PTP client.

| Mode | System time (`CLOCK_REALTIME`) | NIC clocks |
|---|---|---|
| **PPS** (recommended) | disciplined by chrony from the board DPLL 1PPS through the TH500 GP52 input; traceable to GNSS in hardware | server: ts2phc from the GNSS 1PPS; client: ptp4l slave |
| Legacy | phc2sys from the primary NIC clock | server: free-running NIC (not GNSS-traceable); client: ptp4l slave |

Both modes provide a ptp4l grandmaster on every server NIC and, with
`--with-synce`, SyncE (ESMC on every server NIC, `synced` tracking on the
client NIC0). In PPS mode the server announces GNSS loss and recovery through
the SyncE QL and the PTP clockClass, each with a 300 s wait-to-restore.

## Prerequisites

- The TH500 GP52/GP72 PPS kernel driver (`th500_gp52_gp72_pps`), installed
  and loaded on both nodes (README §4). It is provided separately.
- `REAL_TIME_CLOCK_ENABLE=1` on every board NIC. The first setup step sets
  it if needed and asks for one warm reboot (README §3).
- The GNSS receiver on the server (`/dev/ttyACM0` by default).
- ts2phc 4.4 or later on the server to keep steering the NIC PHCs during GNSS
  time-of-day loss (`install_ts2phc.sh`; recommended). With an older running
  version, the receiver-loss test warns and skips only its passive PHC
  holdover checks; the DPLL/GP72 loss and recovery verdict still runs.

## Installation guide

All commands run as root from `scripts/`. Configure the server first.

```bash
# 1. Bring-up (PPS mode)
sudo ./setup_pps.sh --role server --with-synce              # GNSS node
sudo ./setup_pps.sh --role client --with-synce              # client node
#    add --with-comparator on the client to log the cross-node SMA 1PPS phase

# 2. Check (either node; repeat until SETTLED, about 90 min after a DPLL relock)
sudo ./status.sh        # SUMMARY ... time_error_warnings=0, overall: SETTLED

# 3. Optional per-node calibration, once status.sh reports overall: SETTLED
sudo ./calibrate_gp52_gp72.sh --check                       # measure only
sudo ./calibrate_gp52_gp72.sh                               # server
sudo ./calibrate_gp52_gp72.sh --output-latency <N>          # client, N from the server
```

- **Driver latency defaults.** `setup_pps.sh` writes the calibrated defaults
  `capture_latency_ns=209 tsc_cpu_offset_ns=157 output_latency_ns=-6` to
  `/etc/modprobe.d/th500_gp52_gp72_pps.conf` when none are set. A node's own
  calibration in that file is kept.
- **Switching modes.** Run the other mode's setup on both nodes, server
  first: `setup_legacy.sh --role server|client [--with-synce]` or
  `setup_pps.sh ...`. Each setup stops and disables everything left by the
  other mode first.
- **Rollback and removal.** `stop_all.sh` stops every timing service.
  `uninstall_all.sh --yes` removes everything these scripts installed. It
  keeps the OS packages, the kernel driver and its latency options.
- **Diagnostics.**
  - `collect_configs.sh` gathers configs and status from both nodes over SSH,
    from a controller host.
  - `kpi_test.sh --duration 3600` records a KPI window on a node.

## Health thresholds (`status.sh`)

WARN, counted in `time_error_warnings`, when a value exceeds:

| Check | Limit |
|---|---|
| ts2phc / ptp4l / phc2sys offset, NIC PHC vs primary PHC, chrony `CLOCK_REALTIME` − GP52, GP52 sample std-dev | 100 ns |
| `CLOCK_REALTIME` − PHC (PCIe read; 10–12 % of reads exceed 100 ns under RDMA load) | 300 ns |
| GP72 − GNSS 1PPS at the DPLL pins (includes the PLLB output phase of the current lock) | 300 ns |

These are health indicators for a settled node, not O-RAN limits. Expect WARNs
for 2–3 min after a load step and while PLLB settles after a relock.

## Validation results

The measurements come from two nodes, 1 h per run, idle and with synthetic
load: busy loops on all isolated cores, memory-bandwidth loops and 54 Gb/s
RDMA on the PTP port.

| Metric | PPS idle | PPS load | Legacy idle | Legacy load |
|---|---|---|---|---|
| Server system time − GNSS (hardware), mean | +1.2 ns | +1.5 ns | not applicable | not applicable |
| std / max | 16.5 / 78 ns | 16.6 / 72 ns | not applicable | not applicable |
| Server NIC clocks vs GNSS (ts2phc max) | 3 ns | 3 ns | not disciplined | not disciplined |
| Client ptp4l rms | 1.7 ns | 1.7 ns | 1.7 ns | 1.7 ns |
| Server/client phc2sys mean rms | not running | not running | 10.7 / 8.0 ns | 61 / 55 ns |

- Legacy results intentionally report only relative synchronization and servo
  KPIs. GNSS-related time offsets are not applicable because GNSS is not in
  the delivered legacy clock path.
- **Receiver-side GNSS loss in PPS mode.**
  - The production test left ts2phc running and changed no DPLL register.
    Automatic DPLL holdover and recovery passed without a power cycle.
  - With ts2phc 4.4, maximum drift from baseline on the three PHCs was
    28.9 / 28.4 / 27.8 ns; no PHC lost holdover, and normal NMEA steering
    resumed in 2.9 s.
  - PLLB first returned to `0x44` in 95.04 s. Its 13.4-minute post-settle
    recovery slope was +0.067 ns/min, within the ±1 ns/min criterion.
  - The loss was announced within 2 s (QL EEC1, clockClass 7); recovery was
    announced after 300 s of continuous lock (QL PRC, clockClass 6).
- **Mode switch PPS → legacy → PPS, both nodes.**
  - Every setup passed: legacy 162 s / 110 s, PPS 242 s / 288 s (server / client).
  - `status.sh` 2 min after each switch: 0 warnings, except one on the legacy
    server (SyncE QL EEC1 during the expected 300 s wait-to-restore).
    10 min after each switch: 0 warnings.

## Changes in this release

- **Calibration.** New `calibrate_gp52_gp72.sh` for automatic GP52/GP72
  latency calibration. A measured step runs only when the node is SETTLED;
  `--force` overrides. Ctrl-C restores the previous parameters.
- **Wait-to-restore.** 300 s wait-to-restore (G.781) for the SyncE QL and
  the PTP clockClass, after a loss and after a daemon restart, e.g. a setup
  re-run. Only the first lock after boot uses the 10 s hold.
- **Server re-run keeps the PLLB lock.** `dpll_common_path.sh` no longer
  reprograms and restarts a server PLLB that is locked with the target masks
  and priority table (`--restart` forces it). Earlier, every server re-run
  relocked PLLB and could trigger the relock walk below.
- **GNSS-loss tests.** NMEA-loss holdover (`ts2phc_holdover_test.sh`) and
  receiver-side automatic DPLL holdover (`gnss_receiver_loss_test.sh`), plus
  the GP72 vs GNSS comparator. The receiver test never restarts ts2phc; with
  ts2phc 4.4+ it passively checks every configured PHC, the holdover journal,
  return to NMEA steering and one uninterrupted locked recovery window.
- **`status.sh`.**
  - New "time error and jitter" section and the thresholds above.
  - Each source is read once per run.
  - Without root, checks print SKIP instead of WARN.
  - New settled section. The two PLLB-wander lines show `slope: N/A` until the
    30-minute window is complete and end in `SETTLING ...` or `SETTLED`.
- **KPI tools.** `kpi_test.sh`, `kpi_collect.py` and `kpi_report.py`
  (MTIE on timestamps, `--skip SEC`).
- **Hardening.**
  - DPLL I2C read failures abort cleanly, with no writes based on a failed
    read.
  - PASS is printed only after cleanup succeeds.
  - Option validation and `-h/--help` on all scripts.
  - `ptp4l_role.sh` and `setup_legacy.sh` keep a calibrated `delayAsymmetry`.
  - `nmea_relay.py` exits non-zero and removes its link when the GNSS device
    goes away; a partly written sentence is dropped.
  - `lls-c1-links.service` fails when the primary link is missing; a
    missing secondary link stays a warning.
  - `status.sh` reports the ts2phc servo SETTLED only when every configured
    PHC has stable records.
- **Legacy mode.** `setup_legacy.sh` resets the server NIC clock frequency
  and reads TAI−UTC from `leap-seconds.list`.

## Known issues and limitations

- **PLLB relock walk (DPLL vendor issue, open).**
  - Software-forced holdover reproductions can leave a 0.2–2 ppb PLLB
    frequency error: phase walks by up to ±300 ns and PLLB can lose lock
    repeatedly. So far only a power cycle has cleared that reproduced state.
  - The receiver-side automatic-holdover qualification did not reproduce the
    sustained walk: PLLB relocked in 95.04 s and passed the recovery-slope
    criterion without a power cycle.
  - The 300 s wait-to-restore limits what clients see.
  - Watch `status.sh` (PLLB wander and GP72 − GNSS) after any DPLL
    reconfiguration. A client setup always relocks its PLLB.
- **Calibration depends on the lock.** The output calibration absorbs the
  PLLB output phase of the lock it was measured on (−38 / +31 ns seen on two
  locks). Re-run `--check` after a relock.
- **Settling time.** The client `CLOCK_REALTIME` − PHC can sit 100–200 ns
  off for up to 90 min after a relock, then returns to about 0. Do not
  calibrate during that time; the calibration script refuses.
- **Per-lock PLLB phase.** Each PLLB lock has its own output phase relative
  to the GNSS input, and it can drift by tens of ns during the first 1–2 h.
  It shows up in GP72 − GNSS (for example a +48 ns mean on one lock, against
  about 0 on the lock used for calibration), but not in the NIC clocks.
- **Untested scope.**
  - Only synthetic load has been tested, not a full RAN workload.
  - 4 h holdover drifted −5.5 µs; it has not been judged against an
    oscillator holdover spec.
  - The client has no hardware time reference of its own.
