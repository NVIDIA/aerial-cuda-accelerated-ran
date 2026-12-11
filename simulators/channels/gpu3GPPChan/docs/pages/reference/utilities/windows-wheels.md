---
title: Windows Wheels
description: Build and smoke-test Windows wheels with PowerShell.
---

Run the PowerShell builder from the `gpu3GPPChan` directory. Visual Studio
Build Tools 2022 with the Desktop development with C++ workload, `uv`, and git
must be available on `PATH`. Clearing an inherited `CL` environment variable is
safe and prevents unrelated global compiler flags from affecting the build.

The builder provisions CUDA in its isolated PyPI build environment. CMake
downloads the SHA256-pinned MathDx 26.06.1 archive (cuFFTDx 1.7.3 and CUTLASS
4.5.2). No globally installed Python, CUDA Toolkit, or MathDx SDK is required.
SDK headers are compiled without local edits. Configuration first compiles a
small FFT descriptor with the Windows compiler options and stops with a
diagnostic if the unmodified headers are incompatible. An explicitly supplied
`mathdx_DIR` must select the same SDK version. Clear an inherited
`CMAKE_PREFIX_PATH` to avoid unrelated local dependencies:

```powershell
Remove-Item Env:CL -ErrorAction SilentlyContinue
Remove-Item Env:CMAKE_PREFIX_PATH -ErrorAction SilentlyContinue

# Start with the architecture installed in the development machine.
.\tooling\build_wheel.ps1 -CudaArchs 89 -Clean
```

Omit `-CudaArchs 89` to build the script's full default architecture matrix.
Windows wheels bundle thread-safe HDF5 2.2.0 as `gpu3gppchan_hdf5.dll` beside
the extension. Gpu3gppchan and yaml-cpp remain statically linked. The package
registers the bundled DLL directory before importing the extension. HDF5 is
built from unmodified upstream source.

Smoke tests use CUDA device 0 by default, within the devices visible through
`CUDA_VISIBLE_DEVICES`. To select another GPU, such as GPU 6, add `-Gpu 6`
(or `--gpu 6`) to the build command.

The builder automatically smoke-tests each wheel unless invoked with
`-NoSmoke`. Each invocation uses a fresh, short CMake build tree under `%TEMP%`
to avoid inherited permissions and Windows path-length limits in fetched
dependencies. `cppcheck` is disabled only for this isolated wheel CMake
configuration. It does not affect the packaged extension or normal SDK builds.
To install a wheel for manual use, create a project-local virtual environment
with `uv`, then invoke its interpreter explicitly. This works even when
`python` and `python3` resolve only to the Windows Microsoft Store aliases:

```powershell
uv venv .venv --python 3.12
.\.venv\Scripts\Activate.ps1
uv pip install --python .\.venv\Scripts\python.exe (Get-Item dist\gpu3gppchan-*-cp312-abi3-win_amd64.whl)
& .\.venv\Scripts\python.exe .\tooling\use_python_wheel.py
```

For the free-threaded CPython 3.14 wheel, use a separate environment and select
its matching wheel:

```powershell
uv venv .venv-t --python 3.14t
uv pip install --python .\.venv-t\Scripts\python.exe (Get-Item dist\gpu3gppchan-*-cp314-cp314t-win_amd64.whl)
& .\.venv-t\Scripts\python.exe .\tooling\use_python_wheel.py
```

Use `exit()` to leave the Python interactive prompt. To leave the activated
virtual environment, run `deactivate` in PowerShell.

See [Installation](/installation#python) for supported Python versions and wheel behavior.
