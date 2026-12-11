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

# Training from scratch in two stages, both with type-aware band-edge padding (docs/TRAINING.md, "Two-stage training from scratch"):
#
#   stage 1: full allocation (273 PRB, no frequency cropping) on the SIMO, CDM and FDM entries of the data version
#   stage 2: variable PRB widths with bucket training (strat4_exact), warm-started from the EMA weights of stage 1
#
# Both stages train with train.random_freq_crop_pad_mode type_aware: edge-pair padding for the CDM entries, replicate for the
# SIMO and FDM entries (the data supplies the per-sample CDM flag; the network never sees it). At 273 PRB there is no
# padding, so the setting matters in stage 2; it is set in both configs so that the recipe is one consistent setting.
#
#   stage    config                                       warm start
#   1        configs/examples/two_stage_stage1.json       none (random initialisation)
#   2        configs/examples/two_stage_stage2.json       EMA weights of stage 1
#   qat      configs/examples/qat_released.json           EMA weights of stage 2 (--qat); overrides: --train.random_freq_crop_pad_mode
#                                                         type_aware --quant.calibration_pad_mode replicate
#
# The configs hold the recipe (learning rate, epochs, loss weights, data version uma_reduced of
# configs/examples/data_registry_uma_reduced.json); the options below only replace the data and the epochs.
#
# usage (from this framework directory):
#   tools/run_two_stage.sh --data_root DIR [options] [-- EXTRA ARGS]
#
#   --data_root DIR      data root (train.data_root); default $ML_CHEST_DATA_ROOT
#   --output_dir DIR     parent of the run directories (train.output_dir); default experiments
#   --data_version V     data version of the training data (default: the one of the configs, uma_reduced)
#   --data_registry FILE JSON file of own data versions (train.data_registry, docs/DATA.md)
#   --stage1_epochs N    epochs of stage 1 (default: the value of the config)
#   --stage2_epochs N    epochs of stage 2 (default: the value of the config)
#   --stages LIST        1,2 (default), 1 or 2; --stages 2 needs --stage1_ckpt
#   --stage1_ckpt CKPT   stage 1 checkpoint (Lightning checkpoint) to warm-start stage 2 from instead of the stage 1 run of this script
#   --qat                quantisation-aware fine-tuning of the stage 2 weights (needs stage 2)
#   --eval PRB_LIST      per-PRB evaluation (tools/eval_modes.sh: SIMO, CDM and FDM, grid plan v2, pad mode type_aware) of
#                        stage 2 and, with --qat, of the QAT bundle, e.g. --eval 4,10,50,273; the evaluation data are the
#                        versions <eval_prefix>{simo,cdm,fdm} of the evaluation registry (generation: docs/DATA.md)
#   --eval_registry FILE evaluation registry (default configs/examples/data_registry_uma_reduced.json)
#   --eval_prefix P      evaluation version prefix (default synth_eval_a_)
#   --python PY          interpreter (default python)
#   --dry_run            print the commands only
#   -- EXTRA ARGS        appended to every train.py / qat.py call, e.g. -- --train.epochs 1 --limit_train_batches 200
#                        (a smoke run); later arguments override the config and the options above
#
# Outputs: <output_dir>/<log_name>/ with log_name stage1, stage2, qat_type_aware. A stage that finished is NOT re-run: the script
# writes <output_dir>/<log_name>/.stage_done after the training script exited successfully, holding a signature of the call (script,
# config, stage overrides, data / output arguments, contents of the data registry, path and contents of the warm-start checkpoint, extra arguments). A stage
# with a checkpoint but no marker (interrupted), or whose marker has another signature (for example a smoke run with extra arguments,
# then a full run, or a registry that was edited), or whose output (checkpoint, QAT bundle) is missing, is trained again.
set -euo pipefail
cd "$(dirname "$0")/.."

DATA_ROOT="${ML_CHEST_DATA_ROOT:-}"; OUT=experiments; STAGES="1,2"; S1_CKPT=""; S1_EPOCHS=""; S2_EPOCHS=""
QAT=0; EVAL=""; VERSION=""; REGISTRY=""; PY=python; DRY=0; EXTRA=()
EVAL_REG=configs/examples/data_registry_uma_reduced.json; EVAL_PREFIX=synth_eval_a_
while [[ $# -gt 0 ]]; do
  case "$1" in
    --data_root) DATA_ROOT="$2"; shift 2;;
    --output_dir) OUT="$2"; shift 2;;
    --data_version) VERSION="$2"; shift 2;;
    --data_registry) REGISTRY="$2"; shift 2;;
    --stage1_epochs) S1_EPOCHS="$2"; shift 2;;
    --stage2_epochs) S2_EPOCHS="$2"; shift 2;;
    --stages) STAGES="$2"; shift 2;;
    --stage1_ckpt) S1_CKPT="$2"; shift 2;;
    --qat) QAT=1; shift;;
    --eval) EVAL="$2"; shift 2;;
    --eval_registry) EVAL_REG="$2"; shift 2;;
    --eval_prefix) EVAL_PREFIX="$2"; shift 2;;
    --python) PY="$2"; shift 2;;
    --dry_run) DRY=1; shift;;
    --) shift; EXTRA=("$@"); break;;
    -h|--help) sed -n '/^# Training from scratch/,/^set -euo/p' "$0" | sed '$d'; exit 0;;
    *) echo "unknown argument: $1 (see --help)" >&2; exit 2;;
  esac
done
[[ -n "$DATA_ROOT" ]] || { echo "set --data_root (or ML_CHEST_DATA_ROOT)" >&2; exit 2; }
case "$STAGES" in 1,2|1|2) ;; *) echo "--stages must be 1,2, 1 or 2" >&2; exit 2;; esac
if [[ "$STAGES" == 2 && -z "$S1_CKPT" ]]; then echo "--stages 2 needs --stage1_ckpt CKPT" >&2; exit 2; fi
if [[ "$STAGES" != 2 && -n "$S1_CKPT" ]]; then echo "--stage1_ckpt is only used with --stages 2" >&2; exit 2; fi
if [[ $QAT -eq 1 && "$STAGES" == 1 ]]; then echo "--qat fine-tunes the stage 2 weights: use --stages 1,2 or --stages 2" >&2; exit 2; fi

PAD=type_aware             # pad mode of the QAT fine-tuning and of the evaluation (both stages are trained with it by their configs)
QAT_CAL_PAD=replicate      # the post-training calibration stayed with replicate padding (docs/QAT.md)
S1_OVR="${S1_EPOCHS:+--train.epochs $S1_EPOCHS}"
S2_OVR="${S2_EPOCHS:+--train.epochs $S2_EPOCHS}"

COMMON=(--train.data_root "$DATA_ROOT" --train.output_dir "$OUT")
[[ -n "$VERSION" ]] && COMMON+=(--train.data_version "$VERSION")
[[ -n "$REGISTRY" ]] && COMMON+=(--train.data_registry "$REGISTRY")
# The registry that a stage reads: the last --train.data_registry of the extra arguments, else --data_registry, else the one of the
# config of the stage, else $ML_CHEST_DATA_REGISTRY (the order in which train.py / qat.py resolve it). The signature of a stage holds
# the path and the contents of that file.
effective_registry() {
  local cfg="$1" r="" i
  for ((i = 0; i < ${#EXTRA[@]}; i++)); do
    [[ "${EXTRA[i]}" == --train.data_registry ]] && r="${EXTRA[i+1]:-}"
    [[ "${EXTRA[i]}" == --train.data_registry=* ]] && r="${EXTRA[i]#*=}"
  done
  [[ -n "$r" ]] || r="$REGISTRY"
  [[ -n "$r" ]] || r="$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1])).get("train", {}).get("data_registry") or "")' \
                        "configs/examples/$cfg.json" 2>/dev/null || true)"
  [[ -n "$r" ]] || r="${ML_CHEST_DATA_REGISTRY:-}"
  echo "$r"
}
run() { echo "+ $*"; [[ $DRY -eq 1 ]] || "$@"; }
ckpt_of() { echo "$OUT/$1/checkpoints/latest_epoch.ckpt"; }

# train.py / qat.py stage: $1 script, $2 config name, $3 log_name, $4 pretrain checkpoint, $5 config overrides (one string)
stage() {
  local script="$1" cfg="$2" name="$3" pre="$4" ovr="${5:-}"
  local ov=(); [[ -n "$ovr" ]] && read -ra ov <<< "$ovr"
  local i
  # a later --model.pretrain_path would replace the warm start that the signature hashes
  for ((i = 0; i < ${#EXTRA[@]}; i++)); do
    [[ "${EXTRA[i]}" == --model.pretrain_path || "${EXTRA[i]}" == --model.pretrain_path=* ]] &&
      { echo "error: --model.pretrain_path in the extra arguments is not supported (use --stage1_ckpt)" >&2; exit 2; }
  done
  # latest_epoch.ckpt is written after every epoch, so it does not show that the stage finished; the marker below
  # is written only after the training script exited successfully.
  local done_marker="$OUT/$name/.stage_done" sig reg reg_hash=""
  reg="$(effective_registry "$cfg")"; [[ -n "$reg" && -f "$reg" ]] && reg_hash="$reg $(sha256sum < "$reg" | cut -d' ' -f1)"
  # signature: script, config file content, stage overrides, common arguments (data version / root / registry, output
  # directory), contents of the data registry, warm-start checkpoint (path and sha256 of the file) and extra arguments
  sig="$({ printf '%s\n' "$script" "$pre" "$([[ -n "$pre" && -f "$pre" ]] && sha256sum < "$pre" | cut -d' ' -f1)" "${ov[@]}" "${COMMON[@]}" "${EXTRA[@]}" "$reg_hash"
          cat "configs/examples/$cfg.json"; } | sha256sum | cut -d' ' -f1)"
  # the output the next stage / evaluation reads: the checkpoint of a train.py stage, the bundle of qat.py
  local output="$(ckpt_of "$name")"; [[ "$script" == qat.py ]] && output="$OUT/$name/bundle"
  if [[ -f "$done_marker" && "$(cat "$done_marker")" == "$sig" && -e "$output" ]]; then
    echo "== $name: finished (marker $done_marker), skipping"; return
  fi
  if [[ -f "$done_marker" && "$(cat "$done_marker")" == "$sig" ]]; then echo "== $name: marker present but $output is missing, training the stage again"
  elif [[ -f "$done_marker" ]]; then echo "== $name: finished with other arguments (config, warm start or extra arguments differ), training the stage again"
  elif [[ -f "$(ckpt_of "$name")" ]]; then echo "== $name: found a checkpoint but no completion marker (interrupted run?), training the stage again"; fi
  [[ $DRY -eq 1 ]] || rm -f "$done_marker"      # a dry run must not touch the markers
  echo "== $name: $script configs/examples/$cfg.json, warm start from ${pre:-none}"
  local pt=(); [[ -n "$pre" ]] && pt=(--model.pretrain_path "$pre" --model.pretrain_use_ema true)
  run "$PY" "$script" --config "configs/examples/$cfg.json" --train.log_name "$name" "${COMMON[@]}" "${pt[@]}" "${ov[@]}" "${EXTRA[@]}"
  if [[ $DRY -eq 0 ]]; then mkdir -p "$OUT/$name" && printf '%s\n' "$sig" > "$done_marker"; fi
}



prev="$S1_CKPT"
if [[ "$STAGES" != 2 ]]; then
  stage train.py two_stage_stage1 stage1 "" "$S1_OVR"
  prev="$(ckpt_of stage1)"
fi
last=stage1
if [[ "$STAGES" != 1 ]]; then
  stage train.py two_stage_stage2 stage2 "$prev" "$S2_OVR"
  prev="$(ckpt_of stage2)"; last=stage2
fi
QATDIR="qat_$PAD"
if [[ $QAT -eq 1 ]]; then
  stage qat.py qat_released "$QATDIR" "$prev" "--train.random_freq_crop_pad_mode $PAD --quant.calibration_pad_mode $QAT_CAL_PAD"
fi
if [[ -n "$EVAL" ]]; then
  # the three modes of the evaluation registry, one eval_prb.py call per mode (tools/eval_modes.sh)
  run env PY="$PY" REGISTRY="$EVAL_REG" PREFIX="$EVAL_PREFIX" CONFIG="$OUT/$last/config_full.json" \
      tools/eval_modes.sh "$(ckpt_of "$last")" "$PAD" "$OUT/$last/prb_eval_$PAD" "$DATA_ROOT" "$EVAL"
  if [[ $QAT -eq 1 ]]; then
    for m in simo cdm fdm; do
      extra=(); [[ $m == cdm ]] && extra=(--ls_despread)
      run "$PY" eval_prb.py --bundle "$OUT/$QATDIR/bundle" --config "$OUT/$QATDIR/config_full.json" \
          --data_version "${EVAL_PREFIX}$m" --data_registry "$EVAL_REG" --data_root "$DATA_ROOT" --prb_list "$EVAL" \
          --grid_plan v2 --pad_mode "$PAD" --snr_step 5 "${extra[@]}" --out_dir "$OUT/$QATDIR/prb_eval_$PAD/$m"
    done
  fi
fi
