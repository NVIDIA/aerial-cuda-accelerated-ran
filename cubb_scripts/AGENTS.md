# cubb_scripts - Host Install & Helper Scripts

## Purpose

Host-side provisioning and helper scripts for the Aerial SDK. The main entry
is `install/`: a Make-driven installer that brings a bare host (DGX Spark,
Grace Hopper MGX, MGX ARC Pro, Dell R750; per-platform steps differ - follow
`install/README.md`) to a running Aerial system -
platform kernel/GRUB, DOCA/OFED and GPU drivers, NIC firmware, PTP and system
services, then build and start. These scripts run **on the host with sudo**,
not inside the Aerial container.

The installer assumes a clean Ubuntu system. Check the platform's
`UBUNTU_VERSION` in `cuPHY-CP/container/versions.sh` before provisioning
(currently Ubuntu 24.04 for the supported profiles).

## Layout

- `install/` - the host installer: `Makefile` front end, per-step scripts
  (`install_aerial_kernel.sh`, `install_drivers.sh`, `install_nic_fw.sh`,
  `install_services.sh`, `setup_net_ifs.sh`), platform quickstarts
  (`quickstart-aerial.sh`, `quickstart-oai.sh`), and `unit_tests.sh`.
- `auto_lp.py` + `launch_pattern_nrSim.yaml` - launch-pattern generator
  (needs `pyyaml`, `h5py`).
- `autoconfig/` - `auto_*Config.py` generators for testMAC / ru-emulator /
  controller configs and core assignment.
- `getLogs.sh`, `collect_cuBB_artifacts`, `infra/` - log/artifact collection
  and host affinity helpers.

## Install flow (install/Makefile)

- `make prepare` (kernel + GRUB, then reboot) -> `make install` (drivers,
  net, NIC firmware, services) -> `RU_MAC=<mac> make build` ->
  `RU_MAC=<mac> make start_all`.
  First-time provisioning **cannot complete in one invocation**: reboot after
  `make prepare`, and when NIC firmware/settings change `make install`
  intentionally stops with Make status 2 to request a reboot or (GH200, R750,
  MGX ARC Pro) a full cold power cycle - that is the expected handoff, not a
  failure; re-run `make install` afterwards.
- Steps are stamp-file gated under `install/.stamps/`; stamps depend on
  `versions.sh`, so a version bump re-triggers the affected step. From
  `install/` (where the Make targets run), force one step with `rm
  .stamps/<target>` (e.g. `rm .stamps/drivers`). The drivers step also keeps
  per-step sub-stamps `.stamps/drivers_{doca,doca_packages,gpu,toolkit}`, so
  to actually reinstall drivers remove those too - otherwise the recipe
  reruns but each sub-step reports itself already done and skips the work.
  Use `make check` for status. `make clean` removes `build.$ARCH` **and all
  stamps**, so the next run re-executes every install step. Do not clean
  while a NIC firmware or config step is waiting on a reboot or cold power
  cycle: the `nic_fw_power_cycle_required` / `nic_config_power_cycle_required`
  markers live under `.stamps/`, so cleaning deletes the handoff and the next
  `make install` proceeds without the required cycle. Finish the power cycle
  first.
- Useful knobs: `DRYRUN=1` (preview), `VERBOSE=1`, `ASSUME_YES=1`
  (non-interactive), `ISOLCPUS=<list>` (default `4-19`), `PTP_ROLE=master`.
- Version pins come from `cuPHY-CP/container/versions.sh` (the source of
  truth for software versions), sourced through `install/includes.sh`, which
  requires a supported host platform. Install logs default to
  `/var/log/aerial-installer.log` (override with `LOGFILE=`).

## Testing

`install/unit_tests.sh` checks `includes.sh` retry/dry-run helpers and
hardcoded platform profiles. It is not an end-to-end provisioning test.
Before using `bash install/unit_tests.sh` to validate a change, compare its
expected profile values with `cuPHY-CP/container/versions.sh`: those
expectations can become stale when version pins change. There is no CTest
coverage for this directory.
