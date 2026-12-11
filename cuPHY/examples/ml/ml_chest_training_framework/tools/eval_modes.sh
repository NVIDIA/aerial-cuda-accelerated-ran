#!/usr/bin/env bash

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

# Per-mode, per-PRB, per-SNR evaluation of one checkpoint on the <prefix>{simo,cdm,fdm} versions of a data registry
# (docs/RESULTS.md): by default uma_test_{simo,cdm,fdm} of configs/examples/data_registry_uma_reduced.json. One eval_prb.py
# call per test mode, because a call over a mixed test split averages the three modes together.
#
# usage (from this framework directory):
#   tools/eval_modes.sh CKPT PAD_MODE OUT_DIR DATA_ROOT [PRB_LIST]
# env: PY (interpreter, default python), CONFIG (model config, default configs/examples/strat4_exact.json),
#      REGISTRY (data registry, default configs/examples/data_registry_uma_reduced.json),
#      PREFIX (version prefix, default uma_test_; for the synthetic evaluation sets of docs/RESULTS.md:
#      REGISTRY=configs/examples/data_registry_uma_reduced.json PREFIX=synth_eval_a_)
set -euo pipefail
cd "$(dirname "$0")/.."
CKPT="$1"; PAD="$2"; OUT="$3"; ROOT="$4"; PRBS="${5:-4,10,16,64,128,273}"
PY="${PY:-python}"; CONFIG="${CONFIG:-configs/examples/strat4_exact.json}"
REGISTRY="${REGISTRY:-configs/examples/data_registry_uma_reduced.json}"; PREFIX="${PREFIX:-uma_test_}"
for m in simo cdm fdm; do
  extra=(); [[ $m == cdm ]] && extra=(--ls_despread)
  "$PY" eval_prb.py --config "$CONFIG" --ckpt "$CKPT" --data_version "${PREFIX}$m" \
      --data_registry "$REGISTRY" --data_root "$ROOT" \
      --prb_list "$PRBS" --grid_plan v2 --pad_mode "$PAD" --fp16_accum --snr_step 5 "${extra[@]}" \
      --out_dir "$OUT/$m"
done
