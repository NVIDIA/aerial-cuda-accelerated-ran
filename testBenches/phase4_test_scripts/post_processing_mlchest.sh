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

# Check existing MLChEst log evidence. Exit 0 on pass, 1 on failure.
# The summary is written to standard output.

# Infer ML use from existing logs; none of these identifies successful ML traffic directly.
check_mlchest_invocation() {
    local phy_log="$1"
    local ru_log="$2"
    if [[ ! -f "$phy_log" || ! -r "$phy_log" || ! -s "$phy_log" ]]; then
        echo "Error: MLCHEST requires a readable, non-empty PHY log: $phy_log"
        return 1
    fi
    local logs=("$phy_log")
    if [[ -f "$ru_log" && -r "$ru_log" && -s "$ru_log" ]]; then
        logs+=("$ru_log")
    fi
    awk '
        FILENAME == ARGV[1] {
            if (/\[CUPHY[.]PUSCH_RX\] ML-based ChEst initialized:/) {
                initialized++
            }
            if (/\[PHYDRV\].*PUSCH Aggr .*times ===>/ && /\[GPU Run\] \{ DURATION: [0-9.]+ us \}/) {
                timing = $0
                sub(/^.*\[GPU Run\] \{ DURATION: /, "", timing)
                if (timing + 0 > 0) {
                    phy_activity++
                }
            }
            if (/\[CUPHY[.]PUSCH_RX\] ML-based ChEst fallback(:| counter:) scope=full_slot_admission/ ||
                (/\[CUPHY[.]PUSCH_RX\] ML-based ChEst routing( summary)?: scope=full_slot_admission/ &&
                 /mmse_routed_groups=[1-9][0-9]*([[:space:]]|$)/)) {
                diagnostic = "mmse_routed_groups>0"
                if (/ reason=/) {
                    diagnostic = $0
                    sub(/^.* reason=/, "", diagnostic)
                    sub(/[[:space:]].*$/, "", diagnostic)
                }
                routing[diagnostic]++
                routing_records++
            }
            if (/ML-based ChEst.*(failed|rejected|unavailable|mismatch)/ ||
                (/\[(DRV[.]PUSCH|CUPHY[.]PUSCH_RX)\]/ && /[[:space:]]ERR[[:space:]]/) ||
                /PUSCH (setup|run phase .*|signalRunCompletionEvent) returned error/) {
                chest_errors++
            }
        }
        FILENAME != ARGV[1] && /\[RU\].*\| PUSCH slots sent[[:space:]]+\|[[:space:]]+[0-9]+[[:space:]]+\|/ {
            slots = $0
            sub(/^.*\| PUSCH slots sent[[:space:]]+\|[[:space:]]+/, "", slots)
            if (slots + 0 > 0) {
                ru_activity++
            }
        }
        END {
            printf "MLChEst initialization records: %d\n", initialized
            printf "PUSCH PHY activity records: %d\n", phy_activity
            printf "RU records with positive PUSCH slots sent: %d\n", ru_activity
            printf "Full-slot MMSE fallback diagnostic records: %d (rate-limited; not invocation totals)\n", routing_records
            for (diagnostic in routing) {
                printf "  %s: %d records\n", diagnostic, routing[diagnostic]
            }
            printf "ChEst/PUSCH error/rejection records: %d\n", chest_errors
            print "Evidence is indirect: complete matched-run logs and visible ChEst diagnostics are required."
            if (!initialized || !(phy_activity || ru_activity) || routing_records || chest_errors) {
                print "RESULT: FAIL (require ML initialization, PUSCH activity, and no observed full-slot MMSE fallback/rejection/errors)"
                exit 1
            }
            print "RESULT: PASS (MLChEst use inferred; successful ML invocation/completion/correctness not proven)"
        }
    ' "${logs[@]}"
}

show_usage() {
    echo "Usage: $0 <phy_log> [ru_log]"
}

if [[ $# -eq 1 && ( "$1" == "-h" || "$1" == "--help" ) ]]; then
    show_usage
    exit 0
fi

if [[ $# -lt 1 || $# -gt 2 ]]; then
    show_usage >&2
    exit 1
fi

check_mlchest_invocation "$1" "${2:-}"
