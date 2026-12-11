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

# Check MLBFW routing evidence and RU MI correctness. Exit 0 on pass, 1 on failure.
# The summary is written to standard output.

# MI checks output quality; initialization/activity and absence of fallback are
# still required because MI alone does not identify the algorithm that ran.
check_mlbfw_invocation() {
    local phy_log="$1"
    local ru_log="$2"
    if [[ ! -f "$phy_log" || ! -r "$phy_log" || ! -s "$phy_log" ]]; then
        echo "Error: MLBFW requires a readable, non-empty PHY log: $phy_log"
        return 1
    fi
    if [[ ! -f "$ru_log" || ! -r "$ru_log" || ! -s "$ru_log" ]]; then
        echo "Error: MLBFW requires a readable, non-empty matching RU log: $ru_log"
        return 1
    fi
    awk '
        function fields(    i, pair) {
            delete value
            for (i = 1; i <= NF; i++) {
                if (split($i, pair, "=") == 2) value[pair[1]] = pair[2]
            }
        }
        function integer(key) { return value[key] ~ /^[0-9]+$/ }
        function decimal(key) { return value[key] ~ /^-?[0-9]+([.][0-9]+)?$/ }
        function time_of_day(    part) {
            split($1, part, ":")
            return ((part[1] * 60 + part[2]) * 60 + part[3]) * 1000000
        }
        FILENAME == ARGV[1] {
            # Bind RU air-slot epochs to this PHY execution, not just passing
            # summaries from an arbitrary run. Microseconds fit exactly in AWK
            # integers; converting full nanosecond epochs to doubles would not.
            if (/\[APP[.]UTILS\][[:space:]]+CLOCK_REALTIME: [0-9]+[.][0-9]+$/) {
                clock_records++
                split($NF, clock_parts, ".")
                phy_clock_us = clock_parts[1] * 1000000 + int(clock_parts[2] / 1000)
                clock_tod = latest_tod = time_of_day()
            }
            if (clock_records && $1 ~ /^[0-9]+:[0-9]+:[0-9]+[.][0-9]+$/) {
                tod = time_of_day() + int(latest_tod / 86400000000) * 86400000000
                if (tod < latest_tod - 43200000000) tod += 86400000000
                if (tod > latest_tod + 43200000000) tod -= 86400000000
                if (tod > latest_tod) latest_tod = tod
                phy_end_us = phy_clock_us + latest_tod - clock_tod
            }
            if (/\[L2A[.]TICK\] Start time: tick=[0-9]+,/) {
                start_records++
                start_ns = $0
                sub(/^.*Start time: tick=/, "", start_ns)
                sub(/,.*$/, "", start_ns)
                phy_start_us = substr(start_ns, 1, length(start_ns) - 3) + 0
            }
            if (/\[CUPHY[.]BFW\] ML-based BFW initialized:/) {
                initialized++
            }
            if (/\[DRV[.]DLBFW\].*DL PhyBfwAggr[0-9]+ SFN [0-9]+[.][0-9]+ run/) {
                phy_activity++
            }
            if (/\[PHYDRV\].*Aggr DL_BFW .*times ===>/ && /\[GPU Run\] \{ DURATION: [0-9.]+ us \}/) {
                timing = $0
                sub(/^.*\[GPU Run\] \{ DURATION: /, "", timing)
                if (timing + 0 > 0) {
                    phy_activity++
                }
            }
            if (/\[CUPHY[.]BFW\] BFW routing: module=(rZF|rejected), reason=/) {
                diagnostic = $0
                sub(/^.*BFW routing: /, "", diagnostic)
                sub(/, groups=.*$/, "", diagnostic)
                routing[diagnostic]++
                routing_records++
            }
            if (/\[CUPHY[.]BFW\].*ML-based.*BFW.*(failed|rejected|unavailable)/ ||
                (/\[(DRV[.]DLBFW|CUPHY[.]BFW)\]/ && /[[:space:]]ERR[[:space:]]/) ||
                /DL BFW (Setup|run|signalCompletion) returned error/) {
                bfw_errors++
            }
        }
        FILENAME != ARGV[1] && (/[[:space:]]ERR[[:space:]]/ ||
            /[Ee]xception in cplane_cores/ || /Throwing exception:/) {
            ru_errors++
        }
        FILENAME != ARGV[1] && /MLBF_MI_REFERENCE / {
            reference_records++
            print $0
        }
        FILENAME != ARGV[1] && /MLBF_MI_CONFIG / {
            configs++
            fields()
            if (value["version"] != "1" || value["reference"] != "uncompressed" ||
                value["dataset"] != "bfwMlUeGrp" || value["criterion"] != "loss_pct_le_1" ||
                value["noise"] != "1" || value["power"] != "unit_per_prg" ||
                !integer("cells") || value["cells"] + 0 < 1) mi_errors++
            cells = value["cells"] + 0
        }
        FILENAME != ARGV[1] && /MLBF_MI_SUMMARY / {
            fields()
            summaries++
            cell = value["cell"] + 0
            if (configs != 1 || !integer("cell") || cell + 0 >= cells || seen[cell]++ ||
                value["version"] != "1" || value["reference"] != "uncompressed" ||
                !integer("expected") || !integer("completed") || !integer("failed") ||
                !integer("missing") || !integer("errors") || !integer("duplicates") ||
                !decimal("worst_loss_pct") || value["expected"] + 0 <= 0 ||
                value["completed"] + 0 != value["expected"] + 0 ||
                value["failed"] + 0 != 0 || value["missing"] + 0 != 0 || value["errors"] + 0 != 0 ||
                value["worst_loss_pct"] + 0 > 1 || value["result"] != "PASS") mi_errors++
            if (clock_records != 1 || start_records != 1 || phy_start_us < phy_clock_us ||
                phy_end_us <= phy_start_us || !integer("first_slot_us") || !integer("last_slot_us") ||
                value["first_slot_us"] + 0 < phy_start_us ||
                value["last_slot_us"] + 0 < value["first_slot_us"] + 0 ||
                value["last_slot_us"] + 0 > phy_end_us) run_mismatches++
            print $0
        }
        FILENAME != ARGV[1] && /\[RU\].*\| BFW_DL[[:space:]]+[0-9]+[[:space:]]+\|/ {
            slots = $0
            sub(/^.*\| BFW_DL[[:space:]]+/, "", slots)
            if (slots + 0 > 0) {
                ru_activity++
            }
        }
        END {
            printf "MLBFW initialization records: %d\n", initialized
            printf "DL BFW PHY activity records: %d\n", phy_activity
            printf "RU records with positive BFW_DL slots: %d\n", ru_activity
            printf "Fallback/rejection diagnostic records: %d (rate-limited; not invocation totals)\n", routing_records
            for (diagnostic in routing) {
                printf "  %s: %d records\n", diagnostic, routing[diagnostic]
            }
            printf "BFW error/rejection records: %d\n", bfw_errors
            printf "RU error/fatal exception records: %d\n", ru_errors
            printf "RU MI configuration records: %d; reference records: %d; cell summaries: %d; invalid summaries: %d\n", configs, reference_records, summaries, mi_errors
            printf "RU MI observation windows outside the PHY execution (or missing provenance): %d\n", run_mismatches
            print "Routing diagnostics are rate limited; MI verifies output quality, not algorithm identity."
            if (!initialized || !(phy_activity || ru_activity) || routing_records || bfw_errors || ru_errors ||
                configs != 1 || reference_records == 0 || summaries != cells || summaries == 0 || mi_errors || run_mismatches) {
                print "RESULT: FAIL (require matched-run ML initialization/activity, no observed fallback/errors, and complete passing RU MI coverage)"
                exit 1
            }
            print "RESULT: PASS (MLBFW use inferred from routing evidence; RU MI loss <= 1% with full scheduled-group coverage)"
        }
    ' "$phy_log" "$ru_log"
}

show_usage() {
    echo "Usage: $0 <phy_log> <ru_log>"
}

if [[ $# -eq 1 && ( "$1" == "-h" || "$1" == "--help" ) ]]; then
    show_usage
    exit 0
fi

if [[ $# -ne 2 ]]; then
    show_usage >&2
    exit 1
fi

check_mlbfw_invocation "$1" "${2:-}"
