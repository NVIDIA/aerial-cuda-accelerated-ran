---
title: Installation
description: Install gpu3GPPChan through ACAR, standalone source, Python or MATLAB / Octave.
---

gpu3GPPChan provides C++/CUDA, Python and MATLAB/Octave interfaces. Choose an
installation method below. [ACAR](https://github.com/NVIDIA/aerial-cuda-accelerated-ran)
provides the integrated build path. Standalone builds and packaging workflows
are also supported.

| Installation method | Use case | Instructions |
| --- | --- | --- |
| ACAR | Build the C++ library and examples as part of the integrated SDK. | [ACAR build](#acar-build) |
| Standalone source | Build the component library and C++ examples independently. | [Standalone component build](#standalone-component-build) |
| Python | Install a prebuilt package or build Python bindings from source. | [Python](#python) |
| MATLAB / Octave | Build MEX gateways for channel generation. | [MATLAB and Octave](#matlab-and-octave) |

<Tabs>
<Tab title="ACAR">

<span id="aerial-sdk-build" />
<span id="aerial-cuda-accelerated-ran-build" />

## ACAR build

Follow the container setup instructions in the ACAR repository, then launch the
Aerial container from the checkout on the host:

```bash
./cuPHY-CP/container/run_aerial.sh
```

Inside the container, build the channel library and examples:

```bash
cd /opt/nvidia/cuBB
./testBenches/phase4_test_scripts/build_aerial_sdk.sh --targets gpu3gppchan_examples
```

Use the build directory produced by the selected ACAR configuration. Continue
to the [C++ tutorials](/tutorials/cpp) for runnable examples and expected output.

</Tab>
<Tab title="Standalone source">

## Standalone component build

Build inside the Aerial container, or on a Linux host with the required CUDA
Toolkit, compiler, HDF5, yaml-cpp and NVIDIA MathDx/cuFFTdx dependencies. The
[build tools guide](/user-guide/utilities/build-tools) lists supported versions
and host setup details.

### Check dependencies

From the SDK root, enter the component directory and run the read-only check:

```bash
cd simulators/channels/gpu3GPPChan
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
bash tooling/install_deps.sh --check
```

Set `CUDA_HOME` to the installed Toolkit if it is elsewhere. The checker also
requires `gcc-12` and `g++-12`. Install them if reported missing. To install the
remaining Ubuntu dependencies, run `sudo bash tooling/install_deps.sh`, then
repeat the check. This installer does not install the CUDA Toolkit.

### Build C++ library and examples

From the component root:

```bash
bash tooling/build.sh
BUILD_DIR="${GPU3GPPCHAN_STANDALONE_BUILD_DIR:-$PWD/build.$(uname -m)}"
"$BUILD_DIR/examples/sls_chan/sls_chan_ex" -h
"$BUILD_DIR/examples/tdl_chan/tdl_chan_ex" -h
"$BUILD_DIR/examples/cdl_chan/cdl_chan_ex" -h
```

The default output directory is `build.<architecture>`. Set
`GPU3GPPCHAN_STANDALONE_BUILD_DIR` before building to select another directory.
The build defaults to Release 19 model parameters. Optional controls are
`--cuda-archs` for target architectures, `--jobs` for parallelism and `--rel18`
for Release 18 parameters. `bash tooling/build.sh --help` lists all options.
Language-specific build steps are in the Python and MATLAB/Octave tabs.

### Run UMa, TDL and CDL

From the same component directory, run the system-level UMa configuration and
the TDL/CDL examples with their default settings. These commands require a
compatible GPU:

```bash
"$BUILD_DIR/examples/sls_chan/sls_chan_ex" config/statistic_channel_config.yaml
"$BUILD_DIR/examples/tdl_chan/tdl_chan_ex"
"$BUILD_DIR/examples/cdl_chan/cdl_chan_ex"
```

The SLS example prints its configuration and completes TTIs 0–9. The TDL and
CDL examples print their configurations, a completion message and timing
summaries. Each process should exit successfully. See the
[C++ tutorials](/tutorials/cpp) for model-specific options and expected outputs.

</Tab>
<Tab title="Python">

## Python

Use a prebuilt wheel or build the package from source. Both methods below use
an activated Python environment.

### Select a Python environment

The Aerial container's system Python is externally managed (PEP 668), so pip
installations require a virtual environment. From the component checkout,
reuse the component or SDK environment, or create one if neither exists:

```bash
cd /opt/nvidia/cuBB/simulators/channels/gpu3GPPChan
if [ -f python/.venv/bin/activate ]; then
    source python/.venv/bin/activate
elif [ -f /opt/nvidia/cuBB/.venv/bin/activate ]; then
    source /opt/nvidia/cuBB/.venv/bin/activate
else
    python3 -m venv python/.venv
    source python/.venv/bin/activate
fi
python -m pip --version
```

The reported pip path must be inside the selected `.venv`. Keep it active for
installation and the tutorials. If venv creation reports missing `ensurepip`,
install the distribution's matching `python3-venv` package first. On a standalone
host, enter the component checkout instead of the container path above.

<Tabs>
<Tab title="Prebuilt wheel">

### Install a prebuilt wheel

Install `gpu3gppchan` from [PyPI](https://pypi.org/project/gpu3gppchan/):

```bash
python -m pip install gpu3gppchan
python -c 'import gpu3gppchan; print(gpu3gppchan.__version__)'
```

| Component | Wheel requirement |
| --- | --- |
| Python | CPython 3.12–3.14, including free-threaded CPython 3.14 |
| GPU and driver | NVIDIA Ampere (SM 8.0) or newer. Driver supporting CUDA 13 |
| Linux | x86_64 or aarch64. Glibc 2.34 or newer |
| Windows | x86_64. Microsoft Visual C++ Redistributable |

Pip installs the CUDA runtime dependencies. A separate Toolkit is unnecessary
for wheel use. HDF5 and yaml-cpp are bundled. Wheel availability depends on the
platform, Python version and package index.

</Tab>
<Tab title="Build from source">

### Build Python from source

Use the native dependencies described under
[Standalone source](#standalone-component-build). From the component root in
the activated environment:

```bash
python -m pip install -r tooling/requirements.txt
bash tooling/build.sh --python
python -m pip install -e python
python -c 'import gpu3gppchan; print(gpu3gppchan.__version__)'
```

The build step enables native bindings and examples. The editable install
configures the extension used by the Python package. For distributable packages, see [Linux Wheels](/user-guide/utilities/linux-wheels)
and [Windows Wheels](/user-guide/utilities/windows-wheels).

</Tab>
</Tabs>

The version print confirms the package imports. Use [Quickstart](/tutorials/quickstart)
or the [Python tutorials](/tutorials/python) to verify GPU execution.

</Tab>
<Tab title="MATLAB / Octave">

## MATLAB and Octave

Install MATLAB R2022b or later, or GNU Octave 6.x or later, with its development
tools and the native dependencies described under
[Standalone source](#standalone-component-build). A compatible GPU is required.
Octave needs `mkoctfile`, supplied by Ubuntu's `octave-dev` package. The runtime
and development tools must be present inside the build environment, including
when using the Aerial container.

### Build and configure library paths

From the component root in a prepared Linux environment:

```bash
export GPU3GPPCHAN_STANDALONE_BUILD_DIR="${GPU3GPPCHAN_STANDALONE_BUILD_DIR:-$PWD/build.$(uname -m)}"
bash tooling/build.sh --matlab
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$GPU3GPPCHAN_STANDALONE_BUILD_DIR/src:$CUDA_HOME/lib64:/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
ls "$GPU3GPPCHAN_STANDALONE_BUILD_DIR"/matlab/mex_{tdl,cdl,sls}_chan.mex*
```

Set `CUDA_HOME` to the installed Toolkit if it differs from `/usr/local/cuda`.
CMake selects MATLAB when available and otherwise attempts Octave. The listing
must include all three MEX gateways under the selected build directory.

### Launch the runtime

For MATLAB on Ubuntu, the supplied launcher loads the system libcurl needed
by HDF5:

```bash
matlab/run_matlab.sh --interactive
```

For Octave, launch from the same shell:

```bash
octave --path "$GPU3GPPCHAN_STANDALONE_BUILD_DIR/matlab"
```

In either runtime, add the gateway directory and confirm that the functions resolve:

```matlab
addpath(fullfile(getenv('GPU3GPPCHAN_STANDALONE_BUILD_DIR'), 'matlab'));
which mex_tdl_chan
which mex_cdl_chan
which mex_sls_chan
```

Continue to the [MATLAB / Octave tutorials](/tutorials/matlab) to create, run
and release UMa, TDL and CDL channel handles.

### MATLAB and Octave troubleshooting

| Symptom | Action |
| --- | --- |
| `mkoctfile: command not found` | Install the Octave development package. |
| `CURL_OPENSSL_4 not found` | Launch MATLAB with `matlab/run_matlab.sh`. |
| MEX function is not found | Add the build directory's `matlab/` subdirectory to the runtime path. |
| `libgpu3gppchan.so` cannot be loaded | Include the build directory's `src/` subdirectory in `LD_LIBRARY_PATH` before launching. |
| `Invalid handle` | Create a new handle after destroying the channel or restarting the runtime. |

</Tab>
</Tabs>

The same standalone build script supports Python bindings with `--python` and
MATLAB/Octave MEX wrappers with `--matlab`. See
[Build Python from source](#build-python-from-source) and
[MATLAB and Octave](#matlab-and-octave) for prerequisites and complete commands.

## Further details

- [Build tools](/user-guide/utilities/build-tools): dependency setup, build options and wheel packaging.
- [API Reference](/api-reference/cpp): C++, Python and MATLAB/Octave interfaces.
- [Tutorials](/tutorials/quickstart): model runs and expected outputs.
