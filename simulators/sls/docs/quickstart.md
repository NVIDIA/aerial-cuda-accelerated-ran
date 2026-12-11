# Quickstart

## Installation

=== "From source"

    With [uv](https://docs.astral.sh/uv/getting-started/installation/ "uv is our default Python package manager and can be 10–100× faster than pip. We recommend installing it.") installed:

    ```bash
    git clone https://github.com/NVIDIA/aerial-cuda-accelerated-ran.git
    cd aerial-cuda-accelerated-ran/simulators/sls
    uv sync --locked
    ```

    Run commands with `uv run`. The checkout selects Python 3.14 free-threaded
    and installs the locked runtime and development dependencies.

=== "From PyPI"

    Aerial SLS is not yet published on PyPI.

    === "<span title='uv is our default Python package manager and can be 10–100× faster than pip. We recommend installing it.'>uv</span>"

        Create an environment with Python 3.14 free-threaded:

        ```bash
        uv venv --python 3.14t
        ```

        **From PyPI (once published)**

        ```bash
        uv pip install aerial-sls
        ```

    === "No uv"

        Use an activated [virtual environment](https://docs.python.org/3/library/venv.html)
        with Python 3.12 or newer.

        **From PyPI (once published)**

        ```bash
        python -m pip install aerial-sls
        ```

    Both methods install runtime dependencies without the repository lockfile
    or development tools.

    !!! tip "Python 3.14 free-threaded"
        We **strongly recommend Python 3.14 free-threaded** (`3.14t`) with the GIL
        disabled. Parallel scheduling can be **5–8× faster**, while whole-run
        speedups vary; see the [measurements](performance/tricks.md#scheduler-threads).
        Ensure your environment uses it, e.g. `uv venv --python 3.14t`.

??? info "Dependencies and GPU support"
    The package declares these runtime dependencies:

    | Dependency | Version | Installed on |
    |---|---|---|
    | `torch` | `>=2.9.1,<3` | All platforms |
    | `matplotlib` | `>=3.9,<4` | All platforms |
    | `tqdm` | `>=4.67.3,<5` | All platforms |
    | `gpu3gppchan` | `==0.1.7` | Linux and Windows |
    | `cupy-cuda13x` | `>=14` | Linux and Windows |
    | `cuda-python` | `>=13` | Linux and Windows |

    GPU dependencies install automatically on Linux and Windows; macOS uses
    a Python-native implementation of UMa. The default `auto` channel selects
    GPU3GPP when the package is available.

    GPU execution needs NVIDIA Ampere (SM 8.0) or newer, a CUDA 13 driver, and
    [CUDA-enabled PyTorch](https://pytorch.org/get-started/locally/).
    GPU3GPP supports Linux x86_64/aarch64 with glibc 2.34+, and Windows
    x86_64 with the Microsoft Visual C++ Redistributable.
    It installs on every Linux machine, so installing aerial-sls on Linux
    needs glibc 2.34+ even when only the native channel is used.
    Python wheels cover CPython 3.12–3.14, and free-threaded 3.14; see the
    [package prerequisites](https://pypi.org/project/gpu3gppchan/0.1.7/).

## Run

Run a small simulation in a notebook or Python console:

```python
import aerial_sls as sls

sim = sls.Simulation(scene=sls.Scene(num_tiers=0, num_ues_cell=2))
results = sim.run(num_slots=10)
results.summary()
```

See the [Introduction](tutorials/walkthrough.ipynb) for a full example.
