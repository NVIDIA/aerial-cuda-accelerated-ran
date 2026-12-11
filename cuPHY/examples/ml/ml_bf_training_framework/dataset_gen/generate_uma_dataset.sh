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

# Generate the UMa channel dataset the M3 checkpoints were trained on:
#
#   64 gNB antennas   4 rows x 8 cols, dual cross-pol, TR 38.901 element pattern
#   16 UEs            co-scheduled per drop
#   2 RX per UE       1 row x 1 col, dual cross-pol, omni element pattern
#                     (2 layers per UE, so each drop is H [64, 32])
#   3.5 GHz, 50 Hz max Doppler, single sector
#
# The shipped dataset is 100000 drops in 100 shards of 1000, which is 1.6 GB and
# roughly 20 minutes at the ~80 drops/s a recent datacentre GPU sustains. Drop
# NUM_SEEDS to 10000 (10 shards, the minimum the trainer's 80/10/10 split by
# shard accepts) for a quick end-to-end check; training will run, it just
# generalizes less well. Sionna 2 needs Python 3.11+ and PyTorch 2.9.1+.
#
#   ./generate_uma_dataset.sh
#   OUTPUT_DIR=/data/uma NUM_SEEDS=10000 ./generate_uma_dataset.sh
#
# Any extra arguments are forwarded to generate_channels.py.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

PYTHON=${PYTHON:-python3}
OUTPUT_DIR=${OUTPUT_DIR:-$HERE/../datasets/bf_channels_uma_32l}
NUM_SEEDS=${NUM_SEEDS:-100000}
SEED_START=${SEED_START:-1}
SAMPLES_PER_FILE=${SAMPLES_PER_FILE:-1000}

mkdir -p "$OUTPUT_DIR"

exec "$PYTHON" "$HERE/generate_channels.py" \
    --num_seeds "$NUM_SEEDS" \
    --seed_start "$SEED_START" \
    --N_ue 16 \
    --carrier_freq_ghz 3.5 \
    --max_doppler_hz 50.0 \
    --gnb_ant_rows 4 \
    --gnb_ant_cols 8 \
    --gnb_polarization dual \
    --gnb_polarization_type cross \
    --gnb_ant_pattern "38.901" \
    --ue_ant_rows 1 \
    --ue_ant_cols 1 \
    --ue_polarization dual \
    --ue_polarization_type cross \
    --ue_ant_pattern omni \
    --output_dir "$OUTPUT_DIR" \
    --samples_per_file "$SAMPLES_PER_FILE" \
    "$@"
