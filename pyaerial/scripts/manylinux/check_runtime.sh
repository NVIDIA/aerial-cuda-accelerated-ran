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

set -euo pipefail

[[ $(getconf GNU_LIBC_VERSION) == "glibc 2.34" ]] || {
    echo "ERROR: Expected a glibc 2.34 runtime container" >&2; exit 1;
}
if command -v nvcc >/dev/null; then
    echo "ERROR: Runtime validation must not have a system CUDA toolkit" >&2
    exit 1
fi
export PIP_CACHE_DIR=/output/pip-cache
mkdir -p "$PIP_CACHE_DIR"
unset LD_LIBRARY_PATH PYTHONPATH CUDA_HOME CUDA_PATH
check_install() {
    local interpreter="$1" environment="$2"
    shift 2
    local python="$environment/bin/python"
    "/opt/python/$interpreter/bin/python" -m venv --clear "$environment"
    "$python" -m pip install /output/dist/*.whl "$@"
    "$python" -c 'from importlib.metadata import distributions; assert not any("tensorrt" in d.metadata["Name"].lower() for d in distributions()), "Base installation must not install TensorRT"'
    "$python" -m pip check
    "$python" -m pip freeze > "$environment/packages.txt"
    # In separate processes so PyAerial or CuPy cannot preload CUDA for the companion.
    "$python" /output/source/pyaerial/scripts/check_wheel.py --check-companion
    "$python" /output/source/pyaerial/scripts/check_wheel.py
}

check_install cp312-cp312 /output/runtime-venv 'pytest==9.0.2'
check_install cp313-cp313 /output/runtime-venv-cp313
check_install cp314-cp314 /output/runtime-venv-cp314
PYTHON=/output/runtime-venv/bin/python
"$PYTHON" -c 'from pathlib import Path; import sys, aerial, gpu3gppchan; assert all(Path(m.__file__).resolve().is_relative_to(sys.prefix) for m in (aerial, gpu3gppchan))'
"$PYTHON" -c 'import cupy; count = cupy.cuda.runtime.getDeviceCount(); assert count > 0, "GPU smoke tests require a visible GPU"; print(f"Visible GPUs: {count}")'
# A nonempty file makes TrtEngine reach the loader before attempting deserialization.
"$PYTHON" - 2>/output/tensorrt-loader.log <<'PYTHON_CODE'
from tempfile import NamedTemporaryFile

from aerial.phy5g.algorithms import TrtEngine, TrtTensorPrms

with NamedTemporaryFile() as model:
    model.write(b"synthetic model for the missing-runtime check")
    model.flush()
    try:
        TrtEngine(trt_model_file=model.name, max_batch_size=1,
                  input_tensors=[TrtTensorPrms("input", [1])],
                  output_tensors=[TrtTensorPrms("output", [1])])
    except RuntimeError as error:
        assert "pyaerial[trt]" in str(error), error
    else:
        raise AssertionError("TrtEngine unexpectedly found a TensorRT runtime")
PYTHON_CODE
[[ $(</output/tensorrt-loader.log) == *"TensorRT: could not load libnvinfer.so."* ]]
"$PYTHON" /output/source/pyaerial/scripts/tests/test_check_wheel.py
"$PYTHON" -m pytest --import-mode=importlib -q \
    /output/source/pyaerial/tests/test_ldpc_random_data.py \
    /output/source/pyaerial/tests/test_channel_models_compat.py \
    /output/source/simulators/channels/gpu3GPPChan/python/tests/test_wheel_smoke.py
