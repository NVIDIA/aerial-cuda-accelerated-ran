# NVIDIA Aerial SDK Installation

## NIC firmware (DGX Spark and MGX ARC Pro)

`make install` installs the NIC firmware named in `cuPHY-CP/container/versions.sh`.

- **DGX Spark (ConnectX-7).** The installer downloads the image from NVIDIA
  when it is not in `cubb_scripts/install/nic_fw_bundle/`, checks its sha256, and
  unzips it there. The download is covered by the
  [NVIDIA host NIC firmware EULA](https://networking-docs.nvidia.com/hostnicfweula).
  An interactive run asks you to accept it. A non-interactive run stops until you
  read the EULA and set `NIC_FW_ACCEPT_EULA=yes`.
- **MGX ARC Pro (ConnectX-8, PSID `NVD0000000141`).** The installer does not download the image. Unzip the MGX ARC Pro Software and
  Firmware Package (nvonline PID 1158728) and copy the `.signed.bin` file from its `CX8_Firmware` directory to
  `cubb_scripts/install/nic_fw_bundle/` before running `make install`. From the repository root:

  ```bash
  mkdir -p cubb_scripts/install/nic_fw_bundle
  unzip MGX_ARC_Pro_FW_SW_Release_0.8.0.zip 'CX8_Firmware/*.signed.bin' -d /tmp/mgx_arc_pro
  cp /tmp/mgx_arc_pro/CX8_Firmware/*.signed.bin cubb_scripts/install/nic_fw_bundle/
  ```

`install_nic_fw.sh` selects the image for each NIC by its PSID and stops with
the expected directory if the image is missing. Set `NIC_FW_BUNDLE_DIR` to use
a different location. BlueField-3 platforms do not use this directory; they
install the DOCA BFB.

## Quick start

First-time provisioning must be run in stages because the required reboot or
power cycle interrupts the installation. Do not expect `make all` to complete
in one invocation.

### DGX Spark

1. Install `make` if needed, run `make prepare` to install/select the platform kernel and GRUB configuration, then reboot:

   ```bash
   sudo apt update && sudo apt install -y build-essential
   make prepare
   sudo reboot
   ```

2. Install DOCA and the NIC firmware. For a PTP master node, replace the
   command below with `make install PTP_ROLE=master`:

   ```bash
   make install
   ```

   On a clean first-time installation, the installer normally stops with Make
   status 2 and explicitly requests an ordinary reboot so the NIC firmware
   update can take effect. This is an expected handoff when that prompt is
   present. Reboot, then continue:

   ```bash
   sudo reboot
   ```

3. Resume and complete the installation. For a PTP master node, replace the
   command below with `make install PTP_ROLE=master`:

   ```bash
   make install
   ```

4. Build and start the software:

   ```bash
   RU_MAC=<yourWncMac> make build
   RU_MAC=<yourWncMac> make start_all
   ```

### GH200

1. Install `make` if needed, run `make prepare` to install/select the platform kernel and GRUB configuration, then reboot:

   ```bash
   sudo apt update && sudo apt install -y build-essential
   make prepare
   sudo reboot
   ```

2. Install the BFB on both BF3 devices. For a PTP master node, replace the
   command below with `make install PTP_ROLE=master`:

   ```bash
   make install
   ```

   After installing a BFB, the installer stops with Make status 2 and explicitly
   requests a full cold power cycle. This is a normal handoff at this stage when
   that prompt is present. Perform the requested cold cycle, then power the host
   back on. A soft reboot is not sufficient.

3. Resume the installation to apply the BF3 NIC settings. For a PTP master
   node, replace the command below with `make install PTP_ROLE=master`:

   ```bash
   make install
   ```

   If the installer changes the BF3 `mlxconfig` settings, it stops with Make
   status 2 and explicitly requests another full cold power cycle. This is a
   normal handoff when that prompt is present. Perform the requested cold cycle,
   then power the host back on.

4. Resume and complete the installation. For a PTP master node, replace the
   command below with `make install PTP_ROLE=master`:

   ```bash
   make install
   ```

5. Build and start the software:

   ```bash
   RU_MAC=<yourWncMac> make build
   RU_MAC=<yourWncMac> make start_all
   ```

### MGX ARC Pro

MGX ARC Pro provisioning configures only `CX8-0` (`0002:03:00.0` and
`0002:03:00.1`) as `aerial00` and `aerial01`. `CX8-1`/`CX8-2` and LLS-C1
GNSS/DPLL/Telco-IO provisioning are outside this workflow.

1. Install `make` if needed, run `make prepare` to install/select the platform kernel and GRUB configuration, then reboot:

   ```bash
   sudo apt update && sudo apt install -y build-essential
   make prepare
   sudo reboot
   ```

2. Install the driver stack and verify or update all three ConnectX-8 devices.
   For a PTP master node, replace the command below with
   `make install PTP_ROLE=master`:

   ```bash
   make install
   ```

   If the installer updates the ConnectX-8 firmware, it stops with Make status
   2 and explicitly requests a full BMC/host cold power cycle. This is a normal
   handoff when that prompt is present. Perform the requested cold cycle, then
   power the host back on. A soft reboot is not sufficient.

3. Resume the installation to verify the active firmware and apply the required
   ConnectX-8 NIC settings. For a PTP master node, replace the command below
   with `make install PTP_ROLE=master`:

   ```bash
   make install
   ```

   If the installer changes the NIC settings, it stops with Make status 2 and
   explicitly requests another full BMC/host cold power cycle. This is a normal
   handoff when that prompt is present. Perform the requested cold cycle, then
   power the host back on.

4. After a second cold cycle, resume and complete the installation. For a PTP
   master node, replace the command below with
   `make install PTP_ROLE=master`:

   ```bash
   make install
   ```

### Dell R750

The R750 follows the same two-cold-cycle sequence as GH200, but provisions one
BF3 device instead of two.

1. Install `make` if needed, run `make prepare` to install/select the platform kernel and GRUB configuration, then reboot:

   ```bash
   sudo apt update && sudo apt install -y build-essential
   make prepare
   sudo reboot
   ```

2. Install the BFB on the BF3 device. For a PTP master node, replace the
   command below with `make install PTP_ROLE=master`:

   ```bash
   make install
   ```

   After installing the BFB, the installer stops with Make status 2 and
   explicitly requests a full cold power cycle. This is a normal handoff at
   this stage when that prompt is present. Perform the requested cold cycle,
   then power the host back on. A soft reboot is not sufficient.

3. Resume the installation to apply the BF3 NIC settings. For a PTP master
   node, replace the command below with `make install PTP_ROLE=master`:

   ```bash
   make install
   ```

   If the installer changes the BF3 `mlxconfig` settings, it stops with Make
   status 2 and explicitly requests another full cold power cycle. This is a
   normal handoff when that prompt is present. Perform the requested cold cycle,
   then power the host back on.

4. Resume and complete the installation. For a PTP master node, replace the
   command below with `make install PTP_ROLE=master`:

   ```bash
   make install
   ```

---

## Make targets

| Target | Function |
|--------|----------|
| **prepare** | Installs and selects the documented platform kernel and GRUB command line. **Reboot after this**, then run `make install`. |
| **all** | Full flow: `install` -> `build` -> `start_all`. Installs drivers and services, builds Aerial SDK and OAI, then starts gNB and CN5G. Use with `RU_MAC=<mac>`. |
| **install** | Resumable host provisioning: NIC stack/firmware, GPU software where applicable, network names, PTP, and system services. |
| **net** | Sets up network interfaces (e.g. `aerial0x`). |
| **kernel** | Installs the Aerial CUDA kernel. Reboot required after this if the kernel was updated. |
| **drivers** | Installs DOCA, OFED, and GPU drivers. Prompts for confirmation; ensure PTP, VLAN, and RU peer MAC are configured first. |
| **services** | Installs PTP and system services. On a server with a second NIC it also installs `phc2sys_2nd` (see **Second NIC clock**). |
| **build** | Runs `build_aerial` and `build_oai`. |
| **build_aerial** | Builds the Aerial SDK (runs `quickstart-aerial.sh`). Use `PROFILE=` or `BUILD_PRESET`/`BUILD_CMAKE_FLAGS` for variants. |
| **build_oai** | Builds OAI (runs `quickstart-oai.sh --build-only`). Use `RU_MAC=<mac>` if needed. |
| **start_gnb** | Starts the gNB. Set `RU_MAC=<mac>` when invoking. |
| **start_cn** | Starts CN5G. |
| **start_all** | Starts both gNB and CN5G. Set `RU_MAC=<mac>` when invoking. |
| **check** | Strictly checks kernel, driver/network state, exact NIC firmware, services, and role-appropriate PTP status. |
| **help** | Prints target list and usage. |
| **clean** | Phony target (see `make help` for current behavior). |

## Second NIC clock

The PTP port's NIC clock is disciplined by `ptp4l` and synchronized to the system clock by `phc2sys`. Nothing sets the clock
of a second NIC in the same server, for example the second BlueField-3 card of a Grace Hopper server. When the
installer finds a port on a second NIC (a port whose PTP hardware clock differs from the PTP port's clock, among the
platform's fronthaul ports or all `aerial0*` ports), it adds a `phc2sys_2nd` service that synchronizes that NIC's clock to the
clock of the PTP port's NIC. A server with one NIC gets no `phc2sys_2nd`.

A DU and an RU emulator that run on the same server, each on its own NIC, need this: both NICs then share one time.

## Options

- **DRYRUN=1** - Show commands without executing (e.g. `make all DRYRUN=1`).
- **VERBOSE=1** - Print commands before executing.
- **PTP_ROLE=client|master** - Override the default client role in `make install`.
- **PTP_INTERFACE=name** - Override the platform's PTP port. Omit this option to use the default `aerial00` interface.
- **ASSUME_YES=1** - Skip the driver-install confirmation prompt (for automation).
- **RU_MAC=aa:bb:cc:dd:ee:ff** - Set RU MAC address for gNB/OAI (required for `all`, `start_gnb`, `start_all`, and when building OAI with a specific MAC).
- **PROFILE=name** - Aerial build profile file: `oai.conf`, `fapi_10_02.conf`, `fapi_10_04.conf`, or a custom `<name>.conf` (see **Build profiles** below).
- **BUILD_PRESET=preset** - Override Aerial preset: `perf`, `10_02`, `10_04`, `10_04_TM`, `10_04_low_memory`.
- **BUILD_CMAKE_FLAGS="..."** - Override CMake flags for the Aerial build.

## Container image

Build the Aerial container before you run `make build` or `make all`, because the SDK is built inside it. From the
repository root:

```bash
cd cuPHY-CP/container && ./build_base.sh && ./build_devel.sh
```

`make build` stops with this instruction if the container is missing. The prerequisites for the two scripts are in
`cuPHY-CP/container/README.md`.

To use a container image from a registry instead, set `AERIAL_REPO` in `cuPHY-CP/container/setup.sh` and log in with
`docker login <registry>` before `make build`. `make build` stops and prints the login command if the image cannot
be accessed.

## Build profiles (Aerial configuration)

The Aerial build can use different configurations (OAI L2+ default, FAPI 10_02 only, or FAPI 10.04). Use either **make targets** or a **configuration profile**.

- **Make targets:**
  - `make build_aerial` — default (FAPI 10_02 + -DSCF_FAPI_10_04_SRS=ON).
  - `PROFILE=fapi_10_02.conf make build_aerial` — FAPI 10_02 only
  - `PROFILE=fapi_10_04.conf make build_aerial` — FAPI 10.04 (SCF_FAPI_10_04=ON).

- **Profile variable:**  
  Profiles are defined in `install/cmake-profiles/<name>.conf` (each sets `BUILD_PRESET` and `PROFILE_CMAKE_FLAGS`). See `install/cmake-profiles/README.md` for adding custom profiles.

## Examples

```bash
make prepare && sudo reboot
RU_MAC=e8:c7:cf:ac:58:32 make all
```

## Supported provisioning platforms

| Platform | Provisioning behavior |
|---|---|
| DGX Spark | Kernel `6.17.0-1018-nvidia`, 32 x 1-GiB hugepages, DOCA/OFED 3.5/26.07, ConnectX-7 firmware `28.51.1002`, GPU/CUDA, and PTP client on `aerial00` by default. |
| Grace Hopper MGX | Kernel `6.17.0-1018-nvidia-64k`, DOCA/OFED 3.5/26.07 for Ubuntu 24.04, GDRCopy 2.6-1, BF3 BFB installation through rshim0 and rshim1, MIG disabled, and PTP client on `aerial00` by default. |
| Dell PowerEdge R750 | Kernel `6.8.0-1058-nvidia-lowlatency`, 16 x 1-GiB hugepages, Ubuntu inbox mlx5, rshim/MFT, one BF3 BFB through rshim0, BF3 PSID `MT_0000000884`, `aerial00/01`, and PTP client on `aerial00` by default. GPU/A100X provisioning is outside this platform profile. |
| MGX ARC Pro | Kernel `6.17.0-1018-nvidia-64k`, 48 x 512-MiB hugepages, three ConnectX-8 devices targeting firmware `40.97.5572`, `aerial00/01` on ConnectX-8 adapter 0, and PTP client on `aerial00` by default. |
| MGX ARC Pro CR | Same profile as MGX ARC Pro. Detected from DMI board name `HPM` with a per-unit suffix on the product name (`QuantaEdge EGN77C-2U <suffix>`). |

Host provisioning starts after the platform BIOS, Ubuntu installation, disk
layout, users, and management connectivity are ready.

## Scripts

The make targets run executable scripts in this directory (e.g. `install_aerial_kernel.sh`, `install_drivers.sh`, `install_services.sh`, `setup_net_ifs.sh`, `quickstart-aerial.sh`, `quickstart-oai.sh`). You can run any of these scripts directly. Each script supports a `-h` or `--help` option for usage and options.

### PCIe Relaxed Ordering (MGX ARC Pro only)

On MGX ARC Pro, `make install` adds `NVreg_EnablePCIERelaxedOrderingMode=1` to `/etc/modprobe.d/nvidia.conf` (set through `NVIDIA_MODULE_OPTIONS` in `cuPHY-CP/container/versions.sh`), which enables Relaxed Ordering on GPU-originated outbound Memory Write TLPs. The option is specific to this platform and should be installed on both the DU and RU hosts. After writing platform-specific NVIDIA module options, the installer rebuilds all installed initramfs images, including when the GPU driver version is already installed. A failed rebuild stops installation before the GPU step is stamped complete; retrying repeats the rebuild. The driver reads the option at load time, so after writing it the installer reloads the NVIDIA kernel modules (stopping `nvidia-persistenced` and any display manager while they are unloaded), and no reboot is needed. If the modules are in use, for example by running GPU workloads, they stay loaded after the unload attempt; the installer then warns, restarts the services it stopped, and the option applies after the next reboot, so **reboot after GPU workloads finish**.

Verify after the install (or after the reboot, if the reload was skipped): `grep '^EnablePCIERelaxedOrderingMode:' /proc/driver/nvidia/params` prints `EnablePCIERelaxedOrderingMode: 1`. `make check` (`install_drivers.sh --status`) performs the same readback on MGX ARC Pro and fails if the value is not 1.

The option is written by the `gpu` step of `install_drivers.sh`. Editing `versions.sh` or `install_drivers.sh` marks the `drivers` stamp and the `drivers_gpu` sub-stamp stale, so the next `make install` re-runs the step. To force it on a host with unchanged files: `rm .stamps/drivers .stamps/drivers_gpu` (in `cubb_scripts/install/`), then `make install`.
