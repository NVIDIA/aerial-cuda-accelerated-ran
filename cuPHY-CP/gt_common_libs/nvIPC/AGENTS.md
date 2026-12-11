# nvIPC - inter-process IPC library (L2/MAC <-> cuPHY-CP L1)

## Purpose

nvIPC is the transport that carries SCF FAPI messages between the L2/MAC
process and the cuPHY-CP L1 process (and back). It is built as `libnvipc.so`
and is also packaged as a source tarball for L2/MAC partners (see "Partner
packaging" below). The production path is the SHM transport: both processes
run on the same host and communicate through named POSIX shared-memory
objects under `/dev/shm/${prefix}_*`.

In-tree consumers: `cuphyl2adapter` (L1/primary side,
`cuPHY-CP/cuphyl2adapter/lib/nvPHY/nv_phy_mac_transport.cpp`) and `testMAC`
(L2/secondary emulation, `cuPHY-CP/testMAC/testMAC/test_mac.cpp`).

## Read these first

- `include/nv_ipc.h` - public C API: config structs, `nv_ipc_msg_t`, the
  `nv_ipc_t` function-table interface.
- `tests/example/test_ipc.c` - minimal working integrator example (both
  blocking and epoll receive loops).
- `tests/example/nvipc_primary.yaml`, `tests/example/nvipc_secondary.yaml` -
  minimal YAML configs; the secondary one is the L2 template.
- `../README.md` - partner build/packaging guide (parent directory).

## Public headers (`include/`)

All symbols are `extern "C"` unless noted. All `nv_ipc_t` operations return
< 0 on failure.

### `nv_ipc.h`

Core types and the interface vtable.

- Enums: `nv_ipc_module_t` (`NV_IPC_MODULE_PHY`/`NV_IPC_MODULE_PRIMARY` =
  primary, `NV_IPC_MODULE_MAC`/`NV_IPC_MODULE_SECONDARY` = secondary),
  `nv_ipc_transport_t` (`NV_IPC_TRANSPORT_UDP/SHM/DPDK/DOCA`),
  `nv_ipc_mempool_id_t` (`NV_IPC_MEMPOOL_CPU_MSG`, `_CPU_DATA`,
  `_CPU_LARGE`, `_CUDA_DATA`, `_GPU_DATA`).
- `nv_ipc_msg_t` - one IPC message: `{msg_id, cell_id, msg_len, data_len,
  data_pool, msg_buf, data_buf}`. `msg_buf`/`data_buf` point into shared
  pools; see "Message + data buffer split".
- `nv_ipc_config_t` - module type + transport + per-transport union
  (`udp`, `shm`, `dpdk`, `doca`) + `debug_configs`.
- Setup functions: `set_nv_ipc_default_config(cfg, module_type)`,
  `load_nv_ipc_yaml_config(cfg, yaml_path, module_type)`,
  `create_nv_ipc_interface(cfg)` -> `nv_ipc_t*`,
  `nv_ipc_get_instance(prefix)`, `nv_ipc_get_buf_size(cfg, pool_id)`,
  `nv_ipc_get_pool_len(cfg, pool_id)`.
- `struct nv_ipc_t` operations an integrator calls: `tx_allocate` /
  `tx_release`, `rx_allocate` / `rx_release`, `tx_send_msg`,
  `rx_recv_msg`, `tx_tti_sem_post` / `rx_tti_sem_wait` (per-slot sync),
  `get_fd` / `notify` / `get_value` (epoll mode), `ipc_destroy`,
  `cuda_memcpy_to_host/device` (SHM and DOCA perform real copies; UDP
  falls back to a plain CPU copy; on DPDK they are no-op stubs that
  return success without copying - do not rely on them there),
  `gdr_memcpy_to_host/device` (set only by the SHM implementation;
  unset on UDP/DPDK/DOCA instances - do not call them there).
  The `options` argument of `tx_allocate`/`rx_allocate` is reserved; the
  SHM implementation ignores it (pass 0).

### `nv_ipc.hpp`

C++-only: `nv_ipc_parse_yaml_node(cfg, yaml::node*, module_type)` - parse
the `transport` node of an already-loaded YAML document instead of a file
(used by cuphyl2adapter for the controller YAML; see Configuration).

### `nv_ipc_utils.h`

Helpers on top of the core API: `nv_ipc_get_sfn_slot(msg)` /
`sfn_slot_t`, `nv_ipc_set_handle_id(msg, id)`, `nv_ipc_get_ts_send`,
`nv_ipc_shm_rx_poll(ipc)` (pending RX count, SHM only),
`nv_ipc_shm_send_loopback(ipc, msg)` (SHM only; used for SLOT.indication
loopback), `nv_ipc_check_host_pinned_memory(ipc)`, `nv_ipc_dump(ipc)`,
`nv_ipc_set_reset_callback(ipc, cb, args)` (called on peer reconnect;
registered by cuphyl2adapter), `is_module_primary(module_type)`,
`nv_ipc_get_primary_config(ipc)`, `nv_ipc_lookup_config(cfg, prefix,
module_type)` (fetch the primary's saved config without creating an
instance; used by `tests/pcap`), `nv_ipc_dump_config(cfg)`,
`cuda_get_device_count()`, `cuda_is_device_pointer(ptr)` /
`is_device_pointer(ptr)` (inline, no-op unless built with
`NVIPC_CUDA_ENABLE`).

### `nv_ipc_forward.h`

Engineering-debug tap: `nvipc_fw_start(ipc, count)` (count=0 = infinite),
`nvipc_fw_stop`, `nvipc_fw_sem_wait` / `nvipc_fw_sem_timedwait`,
`nvipc_fw_enqueue/dequeue/free`, `nvipc_fw_reset`,
`nvipc_fw_get_started`, `nvipc_fw_get_lost`. When enabled (YAML
`grpc_forward`, or forced by PCAP with a dedicated caching core), every
sent message is additionally enqueued to a `${prefix}_fw` ring for an
external consumer (`tests/dump/ipc_dump.c`, `tests/pcap/`).

### `nv_ipc_dpdk_utils.h`

DPDK-only helpers (require `NVIPC_DPDK_ENABLE`): `nv_ipc_dpdk_init(argv0,
cfg)`, `create_dpdk_task(func, arg, lcore_id)`, `dpdk_print_lcore(info)`.

## Transports

Selected by `cfg->ipc_transport`, normally from YAML key `transport.type`
(case-insensitive string). Each transport has its own `*_config` section in
YAML and in the `nv_ipc_config_t` union.

| `transport.type` | Enum | Status / when used | Build gate |
| --- | --- | --- | --- |
| `shm` | `NV_IPC_TRANSPORT_SHM` | Production L2<->L1 path, same host. Shipped configs state: only "shm" is supported. | always built |
| `udp` | `NV_IPC_TRANSPORT_UDP` | Test/loopback over UDP sockets (defaults 127.0.0.1, ports 38555=MAC/38556=PHY); one datagram = msg part followed by data part | always built |
| `dpdk` | `NV_IPC_TRANSPORT_DPDK` | L2/L1 on separate hosts over NIC; custom eth+VLAN `nvipc_hdr_t` (`dpdk/nv_ipc_dpdk.h`), mbuf chains, lcore polling | `NVIPC_DPDK_ENABLE` (default OFF) |
| `doca` | `NV_IPC_TRANSPORT_DOCA` | Host<->DPU over DOCA comm-channel + DMA (`doca/`) | `NVIPC_DOCA_ENABLE` (default OFF) |

`cuda/` and `gpudata/` are not transports: they implement the `CUDA_DATA`
(GPU buffer via `cuMemAlloc`) and `GPU_DATA` (GDRCopy buffer, needs
`NVIPC_GDRCPY_ENABLE`, default OFF) memory pools used with the SHM
transport. `NVIPC_CUDA_ENABLE` is ON by default; CMake auto-disables it
when the CUDA toolkit is absent or older than 11.3 (the version check
lives in the partner `CMakeLists.txt`).

## SHM transport contract (the L2<->L1 path)

### Roles and startup

- The primary process (L1; `NV_IPC_MODULE_PHY`/`PRIMARY`) creates all
  shared-memory objects and saves its full `nv_ipc_config_t` into the
  `${prefix}_debug` SHM segment (`debug_shm_data_t.primary_configs`).
- The secondary process (L2; `NV_IPC_MODULE_MAC`/`SECONDARY`) only needs
  `transport.type` and `shm_config.prefix` in its YAML
  (`tests/example/nvipc_secondary.yaml`); `create_nv_ipc_interface()`
  blocks in `nv_ipc_efd_open()` until the primary is up, then loads the
  primary's saved config from SHM (the passed-in `cfg` is updated).
- Startup handshake + reconnect use Unix stream sockets
  `/dev/shm/${prefix}_un_sock_server|_client` (`common/nv_ipc_efd.c`,
  `common/fd_share.c`). On reconnect the primary resets both rings and all
  mempools and invokes the callback registered via
  `nv_ipc_set_reset_callback()`.

### SHM objects

All named `${prefix}<suffix>`: `_shm` (both ring headers + the
`packet_info_t[]` array), `_cpu_msg`, `_cpu_data`, `_cpu_large`,
`_cuda_data`, `_gpu_data` (one per enabled pool), `_fw` (forwarder),
`_debug` (saved config + sync counters), `_pcap` (capture cache, when
enabled). Ring label suffixes `_ring_m2s` / `_ring_s2m` denote
primary->secondary / secondary->primary directions.

### Message + data buffer split

One logical message = a small "msg" part plus an optional large "data"
part, from separate pools:

| Pool | Enum value | Holds | Code default (`configs/nv_ipc_config.c`) |
| --- | --- | --- | --- |
| `cpu_msg` | `NV_IPC_MEMPOOL_CPU_MSG` (0) | FAPI message part (always allocated) | 8192 B x 4096 |
| `cpu_data` | `NV_IPC_MEMPOOL_CPU_DATA` (1) | data part (e.g. TX_DATA PDUs) | 576000 B x 1024 |
| `cpu_large` | `NV_IPC_MEMPOOL_CPU_LARGE` (2) | very large data part | 4096000 B x 64 |
| `cuda_data` | `NV_IPC_MEMPOOL_CUDA_DATA` (3) | GPU-accessible data part | pool_len 0 (disabled) |
| `gpu_data` | `NV_IPC_MEMPOOL_GPU_DATA` (4) | GDR-copy data part | pool_len 0 (disabled) |

Mechanics (`shm/nv_ipc_shm_if.c`):

1. Sender sets `msg.msg_id/cell_id/msg_len/data_len` and `msg.data_pool`,
   then calls `tx_allocate()`: always allocates a `cpu_msg` buffer;
   allocates a data buffer from pool `data_pool` only when
   `0 < data_pool < NV_IPC_MEMPOOL_NUM` (any other value, e.g. 0 or -1,
   means msg-only). Failure contract: pool exhaustion returns < 0
   (NVLOGW), but requesting a valid-but-disabled pool (e.g. `cuda_data`
   in the default config) calls `NVLOGF` and terminates the process.
2. Sender fills `msg_buf`/`data_buf`, then `tx_send_msg()`: writes the
   metadata into the shared `packet_info_t[msg_index]` (`msg_id`,
   `cell_id`, `msg_len`, `data_len`, `data_pool`, `data_index`,
   `direction`, `buf_ref_count`; `common/nv_ipc_debug.h`) and enqueues
   only the integer `msg_index` onto the TX ring.
3. Receiver `rx_recv_msg()` dequeues `msg_index`, maps it to the local
   address of that pool buffer, and reconstructs `data_buf` from
   `(data_pool, data_index)` in `packet_info_t`. Only indices cross the
   process boundary, so differing base addresses in the two mappings are
   safe; conversely, a pointer embedded in the payload is meaningless to
   the peer.
4. Receiver calls `rx_release()` (sender side uses `tx_release()` for
   unsent buffers): decrements `packet_info_t.buf_ref_count` and returns
   msg + data buffers to their pools. The forwarder bumps the refcount so
   forwarded messages stay alive.
5. `tx_send_msg()` checks `msg_len <= cpu_msg.buf_size`,
   `data_len <= mempool[data_pool].buf_size`, and
   `data_pool < NV_IPC_MEMPOOL_NUM`; a violation calls `NVLOGF`. `NVLOGF`
   is fatal - it logs and then calls `exit(1)`
   (`cuPHY/nvlog/include/nvlog.h`). Note the asymmetry with step 1: a
   `data_pool >= NV_IPC_MEMPOOL_NUM` is accepted as msg-only by
   `tx_allocate()` and only terminates here, at send time.

### Rings and synchronization

- Two lock-free ring queues (`common/array_queue.h`; head/tail/counters +
  `atomic_ulong` entries) live inside the `${prefix}_shm` segment. Ring
  length = `cpu_msg.pool_len` (`shm_ipc_open`); both rings have the same
  length. There is no separate ring-size config key.
- Sync is eventfd-based (`CONFIG_USE_EVENT_FD=1` in
  `shm/nv_ipc_shm_if.c`; the semaphore variant is compiled out). Two
  consumer styles, both shown in `tests/example/test_ipc.c`:
  - Blocking: `rx_tti_sem_wait()` once per slot, then drain with
    `rx_recv_msg()` until it returns < 0; sender calls
    `tx_tti_sem_post()` once per slot.
  - Epoll: `epoll` on `get_fd()`; on wakeup call `get_value()` to clear,
    then drain. Sender uses `notify(ipc, n)`.
- When `shm_config.cuda_device_id >= 0`, the primary page-locks (pins)
  the `cpu_data` and `cpu_large` pools (`nv_ipc_page_lock`;
  `nv_ipc_check_host_pinned_memory()` verifies at runtime).

### Message layout (SCF FAPI assumption)

`msg_buf` carries the serialized SCF FAPI message. nvIPC's debug/PCAP
helpers assume the packed SCF header layout at offset 0
(`scf_fapi_header_t{message_count, handle_id}`,
`scf_fapi_body_header_t{type_id, length}`, then sfn/slot for slot
messages; struct copies live in `common/nv_ipc_debug.c`).
`nv_ipc_get_sfn_slot()` extracts sfn/slot only for slot-carrying
messages (`msg_id > 0x7F`, plus `ERROR.indication` 0x07). `msg_id` values are the SCF FAPI type IDs (e.g. 0x80
DL_TTI.req, 0x81 UL_TTI.req, 0x82 SLOT.indication, 0x84 TX_DATA.req,
0x85 RX_DATA.indication in the example test).

## Configuration

YAML schema (parsed by `configs/nv_ipc_yaml_parser.cpp`; examples in
`tests/example/` and `cuPHY-CP/cuphycontroller/config/l2_adapter_config_*.yaml`):

- `transport.type`: `shm` (see Transports).
- `transport.shm_config.prefix` (string, < 32 chars): instance name; must
  match between primary and secondary. Required for both roles.
- Primary-only keys: `shm_config.cuda_device_id` (-1 = CPU-only pools),
  `shm_config.mempool_size.{cpu_msg,cpu_data[,cpu_large,cuda_data,gpu_data]}.{buf_size,pool_len}`
  (a pool with `buf_size <= 0` or `pool_len <= 0` is not created).
- `transport.app_config` (primary only): `grpc_forward`, `debug_timing`,
  `pcap_enable`, `pcap_sync_save`, `pcap_shm_caching_cpu_core`,
  `pcap_file_saving_cpu_core`, `pcap_cache_size_bits`
  (`/dev/shm/${prefix}_pcap` size = 2^N), `pcap_file_size_bits`
  (`/var/log/aerial/${prefix}_pcap` max size = 2^N, must be >
  cache_size_bits), `pcap_max_data_size`, `fapi_tb_loc` (default 1),
  `msg_filter[]`, `cell_filter[]` (empty = capture all).
- `nvipc_log`: `log_level` (0-7; <= 3 in production), `fmt_log_path`,
  `fmt_log_name`, `fmt_log_max_size` (MB). Initializes nvlog; log file is
  `<fmt_log_path>/<fmt_log_name>_primary.log|_secondary.log`.
- `load_nv_ipc_yaml_config()` rejects paths containing `..` and
  non-regular files.

Production L1-side values (`cuphycontroller/config/l2_adapter_config_F08.yaml`):
`cpu_msg` 15000 B x 200, `cpu_data` 576000 B x 50, `cpu_large`
4096000 B x 16 - these are per-cell pool lengths; cuphyl2adapter
multiplies each `pool_len` by the cell count before creating the
interface. Multiple independent instances (one prefix each) are configured
as a `transport` list with `transport_id` + `phy_cells`
(`cuphycontroller/config/nvipc_multi_instances.yaml`, parsed via
`nv_ipc_parse_yaml_node`). L2/secondary configures only the prefix and
inherits sizes from the primary.

Code defaults (used when YAML omits keys, and by the hard-coded test
config): see the pool table above; UDP defaults: `msg_buf_size` 152,
`data_buf_size` 150 KiB, ports 38555/38556, loopback addresses.

## Partner packaging (`../pack_nvipc.sh`)

`cuPHY-CP/gt_common_libs/pack_nvipc.sh` builds the source tarball handed
to L2/MAC partners. Details verified against the script body:

- The script `cd`s to its own directory
  (`LOCAL_DIR=$(dirname $(readlink -f "$0"))`).
- Output: `cuPHY-CP/gt_common_libs/nvipc_src.<YYYY.MM.DD>.tar.gz` (UTC
  date) - written next to the script, NOT into /tmp. `/tmp/nvipc_src.$DATE`
  is only the staging tree (override with the `TEMP_SRC_DIR` env var).
- `cuBB_SDK` env var overrides the SDK root; default is `realpath` two
  directories above the script (the repo root). It is used only for
  `cuPHY-CP/container/patches/fmtlog.patch`; `nvlog` is always copied
  from `../../cuPHY/nvlog` relative to the script, i.e. from the current
  checkout regardless of `cuBB_SDK`. With an alternate SDK root the
  tarball therefore mixes that root's patch with local nvlog sources.
- Tarball contents: `nvIPC/`, `cuda_driver_utils/`, `nvlog/` (copied from
  `cuPHY/nvlog`; its CMakeLists is sed-patched to drop
  `find_package(fmt REQUIRED)` and add the bundled fmtlog include path),
  the parent `CMakeLists.txt` (standalone build, `BUILD_NVIPC_ONLY=ON` by
  default), `README.md`, `test_ipc.sh`, `nvipc_unit_test.sh`, plus
  `external/` cloned from github.com at pinned commits: libyaml 0.2.5
  (`2c891fc`), fmtlog (`acd521b`, patched with `fmtlog.patch`, bundling
  fmt `e69e5f9`), yaml-cpp 0.8.0 (`f732014`). Network access to github.com
  is required.
- Partner build (see `../README.md`): `cmake -Bbuild && cmake --build
  build && cmake --install build`; deps `libpcap-dev libcunit1-dev
  libnuma-dev`; options `NVIPC_CUDA_ENABLE` (ON; auto-disabled when no
  CUDA toolkit >= 11.3 is found),
  `NVIPC_FMTLOG_ENABLE` (ON; set OFF for gcc < 7), `CMAKE_BUILD_TYPE`
  (default Release).
- `../libnvipc_pack_test.sh` smoke-tests the newest tarball in
  `gt_common_libs/` by building it in an Ubuntu 22.04 Docker image.

## Tests and debugging tools

- `tests/example/test_ipc.c`: `test_ipc <transport 0=udp|1=shm|2=dpdk|3=yaml> <blocking 0=epoll|1=blocking> <module 0=secondary|1=primary> [yaml_file]`.
  Run via `../test_ipc.sh` from a build directory. README recipe: `test_ipc 3 1 1` (primary) + `test_ipc 3 1 0` (secondary).
- `tests/cunit/nvipc_cunit`: unit test; `../nvipc_unit_test.sh` builds and
  runs it under several CMake configurations (needs the `external/` tree
  produced by `pack_nvipc.sh`).
- `tests/dump/ipc_dump.c` (`NV_IPC_MODULE_IPC_DUMP`): dumps in-flight
  ring/mempool contents; `nv_ipc_dump(ipc)` reports buffers allocated but
  not sent / received but not released.
- `tests/pcap/`: PCAP capture consumer of the forwarder ring.

## Invariants (never violate)

- Pool buffers are owned by nvIPC: never `free()`/`delete`
  `msg.msg_buf`/`msg.data_buf`; return them with `rx_release()` (received
  messages) or `tx_release()` (allocated but unsent), exactly once per
  message.
- Set `msg.data_pool` before `tx_allocate()`; keep
  `msg_len <= cpu_msg.buf_size` and `data_len <= data-pool buf_size`.
- Treat a `< 0` return from `tx_allocate()` as pool exhaustion - it is a
  signal to fix pool sizing (`pool_len`), not to retry in a tight loop on
  the slot path.
- `NVLOGF` is fatal (log + `exit(1)`), never a recoverable error: hit by
  `tx_allocate()` on a disabled pool and by `tx_send_msg()` on oversize
  `msg_len`/`data_len` or `data_pool >= NV_IPC_MEMPOOL_NUM`. Treat these
  as contract violations that kill the process, not as return codes.
- Secondary must use the same `prefix` as the primary and let
  `create_nv_ipc_interface()` overwrite the rest of its config from SHM;
  do not hand-tune pool sizes on the secondary side.
- Only pool-buffer contents are shared with the peer, addressed by
  (pool id, buffer index); never pass raw pointers inside message
  payloads.
