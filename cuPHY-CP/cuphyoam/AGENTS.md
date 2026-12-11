# cuphyoam - OAM Service Library

## Purpose

`cuphyoam` is the OAM (operations, administration, maintenance) service
library of the control plane: a SHARED library `cuphyoamlib` that serves the
Aerial control RPCs (cell-parameter updates, FAPI stream, UL pcap capture,
fault injection), the P9 / SCF FAPI message RPC, and a push-notification
channel over gRPC. It is linked by `cuphycontroller` examples, `cuphydriver`,
`aerial-fh-driver`, `testMAC`, `nvPHY`, `ru-emulator`, and the DLC test bench -
a signature change here ripples across most of cuPHY-CP.

## Layout

- `proto/` - the wire contract: `aerial_common.proto` (control RPCs),
  `aerial_push_notification.proto`, `scf_fapi_p9.proto` (P9 `HandleMsg`). Changing these
  changes the client-facing gRPC API (see Build for the codegen flow).
- `src/` - services: `scf_fapi_oam_services.cpp` (P9/SCF OAM RPCs),
  `push_notification_svc.cpp`, `cus_conn_mgr.cpp`, `common_svc.cpp`,
  `yang_model_manager.cpp` (libyang-based YANG model manager), `utils.cpp`.
- `inc/cuphyoam.hpp` - public header.
- `examples/` - Python CLI clients (`aerial_cell_*.py`, capture/test-stream
  tools) and C++ test clients (`test_grpc_cpp_client.cpp`,
  `p9_msg_client_grpc_test.cpp`, `libyang_test.cpp`, ...). These are manual
  harnesses; there is no CTest lane in this directory.

## Build

- Proto codegen runs at build time with the **system** `protoc` and
  `grpc_cpp_plugin` / `grpc_python_plugin` (both REQUIRED at configure);
  codegen writes C++ and Python stubs to the build dir, but only the C++
  (`*.pb.cc`, `*.grpc.pb.cc`) is compiled into `cuphyoamlib`; the Python
  modules (`*_pb2.py`, `*_pb2_grpc.py`) are never compiled. The stubs land
  in `<build-dir>/cuPHY-CP/cuphyoam`, and the `examples/` clients find
  them in inconsistent ways: clients append `.`, and some also append
  `$cuBB_SDK/build/cuPHY-CP/cuphyoam` or the relative
  `../../../build/cuPHY-CP/cuphyoam` (both assume a build dir named
  `build`). The testMAC wrappers `cd` into the build dir first. With a
  preset build dir (e.g. `build-cicd-test-x86`), those build-specific paths
  do not match; run the
  clients with `PYTHONPATH=<build-dir>/cuPHY-CP/cuphyoam` or from a
  directory containing the stubs.
- `ENABLE_YANG_PARSER` (default ON) pulls in system `libyang>=2.1.88` and
  `libyang-cpp>=1.1.0` via pkg-config and defines `ENABLE_YANG_PARSER=1` in
  the library; turning it OFF removes the YANG model manager's backing
  dependency.
- Links `nvipc`, `nvlog`, `app_config`; does not link `sdk::warnings`.
  It still inherits the root warnings-as-errors flags when
  `ENABLE_IMPLICIT_CONVERSION_WARNINGS=OFF` (default), so warnings in
  `cuphyoamlib` and its example binaries can fail the default build
  (see root `AGENTS.md` -> Build).
