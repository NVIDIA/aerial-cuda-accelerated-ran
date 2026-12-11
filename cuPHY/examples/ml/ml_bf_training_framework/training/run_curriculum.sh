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

# Reproduce the two M3 checkpoints. See README.md section 6.
#
#   ./run_curriculum.sh m3         # sum-rate M3, from scratch (6000 epochs)
#   ./run_curriculum.sh m3_alpha   # alpha-fair fine-tune of m3 (2 x 400 epochs)
#   ./run_curriculum.sh all        # both, in order
#
# m3_alpha warm-starts from $OUT_BASE/m3/best_model.pt; set M3_CKPT to start it
# from another m3 checkpoint instead. Override anything through the environment:
#   CHANNEL_DIR=/data/uma OUT_BASE=/data/runs GPU=1 ./run_curriculum.sh m3

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

PYTHON=${PYTHON:-python3}
CHANNEL_DIR=${CHANNEL_DIR:-$HERE/../datasets/bf_channels_uma_32l}
OUT_BASE=${OUT_BASE:-$HERE/../runs}
GPU=${GPU:-0}
EPOCHS_M3=${EPOCHS_M3:-6000}
EPOCHS_ALPHA=${EPOCHS_ALPHA:-400}
BATCHES_PER_EPOCH=${BATCHES_PER_EPOCH:-100}

TRAIN="$HERE/train_mlbf.py"
M3_DIR="$OUT_BASE/m3"
ALPHA1_DIR="$OUT_BASE/m3_alpha_ft1"
ALPHA_DIR="$OUT_BASE/m3_alpha"
M3_CKPT=${M3_CKPT:-$M3_DIR/best_model.pt}

# M3 architecture, sampling and the cap-aware signal, shared by every stage.
# The architecture flags restate the trainer defaults so the recipe reads whole.
COMMON=(
    --channel_dir "$CHANNEL_DIR" --gpu "$GPU"
    --d_ue 32 --n_heads 4 --kv_heads 1 --n_tx_layers 1 --d_ffn 32
    --t_per_ue 2 --local_hidden 32 --output_hidden 64
    --h_conv_channels 8 --h_pool mean --n_stages 2 --stage_weights 0.3,1.0
    --snr_dist uniform --snr_min 0 --snr_max 30 --snr_var 5
    --rank_weights 1,4,2,5 --min_ue 2 --max_ue 16 --mixed_prob 0.5
    --cap_hinge 0.5 --cap_hinge_target 183 --cap_hinge_K 32 --cap_hinge_snr 20
    --cap_replay_prob 0.25 --select_cap_aware
    --batch_size 256 --batches_per_epoch "$BATCHES_PER_EPOCH" --patience 300
)

# The alpha fine-tune: alpha-fairness 0.1, MMSE-form rZF (lambda = 0.3 K) and
# the CUDA-parity physics in the loop. Model selection takes the latest cap-passing epoch, since gap recovery is a
# sum-rate criterion. The final epoch is always checkpointed.
ALPHA=(
    --loss alpha --alpha 0.1
    --physics_mode cuda_parity_fastchol --rzf_lambda_c 0.3
    --select_mode latest --seed 1
    --epochs "$EPOCHS_ALPHA" --lr_t0 "$EPOCHS_ALPHA" --ckpt_every "$EPOCHS_ALPHA"
)

require() {
    if [[ ! -f "$1" ]]; then
        echo "error: expected $1 from an earlier stage." >&2
        echo "       Run that stage first, or point OUT_BASE / M3_CKPT at it." >&2
        exit 1
    fi
}

# Start a stage in an empty directory. A previous run's outputs are moved to
# <dir>.prev-<timestamp>, never deleted, so its checkpoints can neither be
# picked up by this run nor lost to it.
fresh_dir() {
    if [[ -d "$1" ]] && [[ -n "$(ls -A "$1")" ]]; then
        local old
        old="$1.prev-$(date +%Y%m%d-%H%M%S)"
        echo "== moving the previous run in $1 to $old"
        mv "$1" "$old"
    fi
    mkdir -p "$1"
}

# Final weights of an alpha step: its last-epoch checkpoint (raw, not EMA),
# or best_model.pt if the run stopped early. The directory is fresh (see
# fresh_dir), so either file was written by this run.
last_ckpt() {
    if [[ -f "$1/checkpoint_ep$EPOCHS_ALPHA.pt" ]]; then
        echo "$1/checkpoint_ep$EPOCHS_ALPHA.pt"
    else
        echo "$1/best_model.pt"
    fi
}

# m3: sum rate, from scratch, reference LU physics. Cosine restarts every
# 200 / 400 / 800 ... epochs with the peak LR halved each cycle. Seeded like
# the alpha passes, so reruns differ only by cuBLAS/cuSOLVER non-determinism.
stage_m3() {
    echo "== m3 -> $M3_DIR"
    fresh_dir "$M3_DIR"
    "$PYTHON" -u "$TRAIN" "${COMMON[@]}" \
        --output_dir "$M3_DIR" \
        --loss sumrate --physics_mode fast --seed 1 \
        --epochs "$EPOCHS_M3" --lr 1e-3 --lr_t0 200 --lr_tmult 2 \
        2>&1 | tee "$M3_DIR/console.log"
}

# m3_alpha: two warm-started passes, lr 1e-4 then 5e-5. The second pass's
# last-epoch weights are the shipped m3_alpha.
stage_m3_alpha() {
    require "$M3_CKPT"
    local refs=()
    [[ -f "$M3_DIR/wmmse_references.json" ]] && refs=(--ref_file "$M3_DIR/wmmse_references.json")

    # Copy the starting checkpoint first: M3_CKPT may sit inside a directory
    # that fresh_dir is about to move (e.g. a previous m3_alpha run).
    local start="$OUT_BASE/m3_alpha_init.pt"
    mkdir -p "$OUT_BASE"
    if [[ "$(realpath "$M3_CKPT")" != "$(realpath -m "$start")" ]]; then
        cp "$M3_CKPT" "$start"
    fi

    echo "== m3_alpha 1/2 (lr 1e-4, from $M3_CKPT) -> $ALPHA1_DIR"
    fresh_dir "$ALPHA1_DIR"
    "$PYTHON" -u "$TRAIN" "${COMMON[@]}" "${ALPHA[@]}" "${refs[@]}" \
        --output_dir "$ALPHA1_DIR" --lr 1e-4 --resume "$start" \
        2>&1 | tee "$ALPHA1_DIR/console.log"

    local step1
    step1="$(last_ckpt "$ALPHA1_DIR")"
    require "$step1"
    refs=(--ref_file "$ALPHA1_DIR/wmmse_references.json")

    echo "== m3_alpha 2/2 (lr 5e-5, from $step1) -> $ALPHA_DIR"
    fresh_dir "$ALPHA_DIR"
    "$PYTHON" -u "$TRAIN" "${COMMON[@]}" "${ALPHA[@]}" "${refs[@]}" \
        --output_dir "$ALPHA_DIR" --lr 5e-5 --resume "$step1" \
        2>&1 | tee "$ALPHA_DIR/console.log"

    local final
    final="$(last_ckpt "$ALPHA_DIR")"
    cp "$final" "$ALPHA_DIR/m3_alpha.pt"
    echo "== m3_alpha weights: $ALPHA_DIR/m3_alpha.pt (from $(basename "$final"))"
}

case "${1:-}" in
    m3)       stage_m3 ;;
    m3_alpha) stage_m3_alpha ;;
    all)      stage_m3; stage_m3_alpha ;;
    *)
        echo "usage: $0 {m3|m3_alpha|all}" >&2
        exit 2
        ;;
esac
