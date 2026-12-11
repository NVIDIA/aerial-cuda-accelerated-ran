#!/bin/bash

# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

# Exit on first error
set -euo pipefail

# Switch to PROJECT_ROOT directory
SCRIPT=$(readlink -f $0)
SCRIPT_DIR=$(dirname $SCRIPT)
PROJECT_ROOT=$(dirname $SCRIPT_DIR)
cd $PROJECT_ROOT

# shellcheck source=_env.sh
source "${SCRIPT_DIR}/_env.sh"

echo "${SCRIPT} starting..."

# Keep the wheel tooling under the same checks as the Python API. Other legacy
# scripts have separate callers and are outside this packaging lane.
WHEEL_SCRIPTS=(scripts/check_wheel.py scripts/check_companion_wheel.py scripts/wheel_notices.py)
WHEEL_TESTS=(scripts/tests)

echo "pyAerial: Static analysis with flake8..."
"${PYTHON}" -m flake8 --color=always --config=./scripts/.flake8 ./src/aerial ./tests \
    "${WHEEL_SCRIPTS[@]}" "${WHEEL_TESTS[@]}"
echo "Success."

echo "pyAerial: Static analysis with pylint..."
"${PYTHON}" -m pylint --output-format=colorized --rcfile scripts/.pylintrc ./src/aerial \
    "${WHEEL_SCRIPTS[@]}"

echo "pyAerial: Static type checking..."
"${PYTHON}" -m mypy --color-output src/aerial "${WHEEL_SCRIPTS[@]}" "${WHEEL_TESTS[@]}" \
    --no-incremental \
    --disallow-incomplete-defs \
    --disallow-untyped-defs \
    --no-strict-optional \
    --disable-error-code attr-defined

echo pyAerial: Verify docstring coverage...
pushd src > /dev/null
"${PYTHON}" -m interrogate -vv --omit-covered-files
popd > /dev/null
"${PYTHON}" -m interrogate -vv --fail-under=100 "${WHEEL_SCRIPTS[@]}" "${WHEEL_TESTS[@]}"

# Finished
echo $SCRIPT finished with success.
