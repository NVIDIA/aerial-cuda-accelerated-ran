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

# Run TDL and CDL channel examples with -d to generate H5 files for multiple
# cell/UE/mode combinations. After each run, verification is executed immediately
# on the H5 files just produced (run test -> dump H5 -> verify). A focused CDL-C
# run also checks customized per-link AOD means, ASD spreads, and pathloss gains.
#
# Usage:
#   ./run_tdl_cdl_verify.sh [OPTIONS]
#
# Options:
#   -b, --build-dir DIR   Build directory containing tdl_chan_ex and cdl_chan_ex (required)
#   -o, --out-dir DIR     Directory for H5 output and run (default: build-dir/chan_verify_h5)
#   -s, --sdk-dir DIR     Aerial SDK root containing this verifier (optional)
#   -p, --python PATH     Python interpreter (default: $PYTHON_BIN or python3)
#       --junit-xml FILE  Focused-check JUnit report (default: out-dir/pytest.xml)
#   -n, --ntti N          Number of TTIs per run (default: 4; H5 saved at TTI 0, n/2, n-1)
#   -q, --quick           Four configs: 1c1u 4x4 modes 0/1, 2c1u 2x2 mode 1,
#                         and 2c2u 4x4 mode 0, plus full D/E and simplified A10/D10/D30
#   -t, --tti0-only       Verify only TTI0 for original cases; added profiles verify all saved TTIs
#
# Test modes: 0 = CIR only (time domain); 1 = CIR + CFR on PRBG; 2 = CIR + CFR on SC and PRBG
#   -h, --help            This help
#
# Example from SDK repo root:
#   ./simulators/channels/gpu3GPPChan/util/tdl_cdl_verification/run_tdl_cdl_verify.sh \
#       -b /path/to/build/simulators/channels/gpu3GPPChan/examples
#
# Example from build dir:
#   cd /path/to/build/simulators/channels/gpu3GPPChan/examples
#   /path/to/gpu3GPPChan/util/tdl_cdl_verification/run_tdl_cdl_verify.sh -b .

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
COMPONENT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
source "$COMPONENT_ROOT/tooling/detect_environment.sh"
SDK_ROOT=""
BUILD_DIR=""
OUT_DIR=""
NTTI=4
QUICK=""
TTI0_ONLY=""
PYTHON_REQUEST="${PYTHON_BIN:-}"
JUNIT_XML=""

usage() {
    sed -n '22,36p' "$0" | sed 's/^# \?//'
    echo ""
    echo "Current defaults: -n $NTTI, -o chan_verify_h5 under build-dir"
}

while [ $# -gt 0 ]; do
    case "$1" in
        -b|--build-dir)   BUILD_DIR="$2"; shift 2 ;;
        -o|--out-dir)     OUT_DIR="$2";   shift 2 ;;
        -s|--sdk-dir)     SDK_ROOT="$2";  shift 2 ;;
        -p|--python)      PYTHON_REQUEST="$2"; shift 2 ;;
        --junit-xml)      JUNIT_XML="$2"; shift 2 ;;
        -n|--ntti)        NTTI="$2";      shift 2 ;;
        -q|--quick)       QUICK=1;        shift 1 ;;
        -t|--tti0-only)   TTI0_ONLY=1;    shift 1 ;;
        -h|--help)        usage; exit 0 ;;
        *) echo "Unknown option: $1"; usage; exit 1 ;;
    esac
done

gpu3gppchan_detect_runtime || exit 1
gpu3gppchan_detect_python "$PYTHON_REQUEST" || exit 1
PYTHON_VERIFY_BIN="$GPU3GPPCHAN_PYTHON_BIN"

if [ -z "$BUILD_DIR" ]; then
    echo "Error: -b/--build-dir is required (directory containing tdl_chan_ex and cdl_chan_ex)."
    usage
    exit 1
fi

BUILD_DIR="$(cd "$BUILD_DIR" && pwd)"
if [ -z "$OUT_DIR" ]; then
    OUT_DIR="${BUILD_DIR}/chan_verify_h5"
else
    OUT_DIR="$(cd "$OUT_DIR" 2>/dev/null && pwd || echo "$OUT_DIR")"
fi

TDL_EXE="${BUILD_DIR}/tdl_chan/tdl_chan_ex"
CDL_EXE="${BUILD_DIR}/cdl_chan/cdl_chan_ex"

if [ ! -x "$TDL_EXE" ]; then
    echo "Error: TDL executable not found or not executable: $TDL_EXE"
    exit 1
fi
if [ ! -x "$CDL_EXE" ]; then
    echo "Error: CDL executable not found or not executable: $CDL_EXE"
    exit 1
fi

if [ -n "$SDK_ROOT" ] &&
   [ -f "$SDK_ROOT/simulators/channels/gpu3GPPChan/util/tdl_cdl_verification/verify_tdl_cdl.py" ]; then
    VERIFY_COMPONENT_ROOT="$SDK_ROOT/simulators/channels/gpu3GPPChan"
else
    VERIFY_COMPONENT_ROOT="$COMPONENT_ROOT"
fi

VERIFY_TDL_CDL="$VERIFY_COMPONENT_ROOT/util/tdl_cdl_verification/verify_tdl_cdl.py"
VERIFY_REPEATABILITY="$VERIFY_COMPONENT_ROOT/util/tdl_cdl_verification/verify_repeatability.py"
ANALYZE_CDL_ANGLES="$VERIFY_COMPONENT_ROOT/util/analyze_cdl_angles.py"
FOCUSED_TESTS="$VERIFY_COMPONENT_ROOT/util/tdl_cdl_verification/test_tdl_cdl.py"
if [ -f "$VERIFY_TDL_CDL" ] && [ -f "$VERIFY_REPEATABILITY" ] &&
   [ -f "$ANALYZE_CDL_ANGLES" ] && [ -f "$FOCUSED_TESTS" ]; then
    PYTHON_VERIFY=1
else
    echo "ERROR: one or more required Python verifiers were not found."
    exit 1
fi

if [ "$PYTHON_VERIFY" -eq 1 ]; then
    gpu3gppchan_require_python_imports "$PYTHON_VERIFY_BIN" "h5py,numpy,pytest" || exit 1
fi

mkdir -p "$OUT_DIR"
JUNIT_XML="${JUNIT_XML:-$OUT_DIR/pytest.xml}"
echo "=============================================="
echo "TDL/CDL verify: build=$BUILD_DIR, out=$OUT_DIR, nTti=$NTTI"
echo "=============================================="

run_tdl() {
    c="$1"; u="$2"; tx="$3"; rx="$4"; mode="$5"
    local profile="${6:-A}" spread="${7:-30}" pdp="${8:-auto}"
    local k_factor="${9:-}" precision="${10:-32}"
    local extra_args=()
    [[ -z "$k_factor" ]] || extra_args+=(-K "$k_factor")
    [[ "$precision" != 16 ]] || extra_args+=(-p)
    local pdp_args=()
    [[ "$pdp" == simplified || ( "$pdp" == auto && "$profile" == A ) ]] || pdp_args=(-a)
    echo "[TDL] cells=$c UEs=$u ant=${tx}x${rx} mode=$mode"
    rm -f -- "$OUT_DIR"/tdlChan_${c}cell${u}Ue_${tx}x${rx}_${profile}*runMode${mode}_*.h5
    (cd "$OUT_DIR" && "$TDL_EXE" "${extra_args[@]}" -P "$profile" -S "$spread" "${pdp_args[@]}" -c "$c" -u "$u" -t "$tx" "$rx" -l 4096 -n "$NTTI" -m "$mode" -d) || return 1
}

run_cdl() {
    c="$1"; u="$2"; tm="$3"; tn="$4"; tp="$5"; rm="$6"; rn="$7"; rp="$8"; mode="$9"
    local profile="${10:-A}" k_factor="${11:-}" precision="${12:-32}"
    local extra_args=()
    [[ -z "$k_factor" ]] || extra_args+=(-K "$k_factor")
    [[ "$precision" != 16 ]] || extra_args+=(-p)
    echo "[CDL] cells=$c UEs=$u tx=$tm,$tn,$tp rx=$rm,$rn,$rp mode=$mode"
    n_bs_ant=$((tm * tn * tp))
    n_ue_ant=$((rm * rn * rp))
    rm -f -- "$OUT_DIR"/cdlChan_${c}cell${u}Ue_${n_bs_ant}x${n_ue_ant}_${profile}*runMode${mode}_*.h5
    # The example CLI consumes the full [M_g, N_g, M, N, P] antenna shape.
    # The verification matrix varies [M, N, P] and uses one panel group.
    (cd "$OUT_DIR" && "$CDL_EXE" "${extra_args[@]}" -P "$profile" -c "$c" -u "$u" \
        -t 1 1 "$tm" "$tn" "$tp" -r 1 1 "$rm" "$rn" "$rp" \
        -l 4096 -n "$NTTI" -m "$mode" -d) || return 1
}

TDL_TOTAL=0
TDL_FAIL=0
CDL_TOTAL=0
CDL_FAIL=0
VERIFY_TOTAL=0
VERIFY_FAIL=0

verify_h5_files() {
    local channel="$1" antenna_shape="$2" c="$3" u="$4" mode="$5" profile="${6:-A}"
    local expected_k="${7:-}" f found_h5=0
    local expected_args=()
    [[ -z "$expected_k" ]] || expected_args+=(--expected-k-factor-db "$expected_k")
    for f in "$OUT_DIR"/"${channel,,}Chan_${c}cell${u}Ue_${antenna_shape}_${profile}"*"runMode${mode}"_*.h5; do
        [ -e "$f" ] || break
        # D/E also check later epochs to exercise specular Doppler evolution.
        if [[ -n "$TTI0_ONLY" && "$profile" != D && "$profile" != E ]]; then
            case "$f" in *TTI0.h5) ;; *) continue ;; esac
        fi
        found_h5=1
        echo "--- Verify $channel: $f ---"
        VERIFY_TOTAL=$((VERIFY_TOTAL + 1))
        if ! "$PYTHON_VERIFY_BIN" "$VERIFY_TDL_CDL" "${expected_args[@]}" "$f"; then
            VERIFY_FAIL=$((VERIFY_FAIL + 1))
        fi
    done
    if [ "$found_h5" -eq 0 ]; then
        echo "ERROR: no $channel H5 file matched the completed run"
        VERIFY_TOTAL=$((VERIFY_TOTAL + 1))
        VERIFY_FAIL=$((VERIFY_FAIL + 1))
    fi
}

verify_custom_cdl_angles() {
    local reference_dir="$OUT_DIR/custom_angle_reference"
    local pathloss_dir="$OUT_DIR/custom_angle_pathloss"
    local f reference_file found_h5=0
    for f in "$pathloss_dir"/cdlChan_1cell8Ue_2x1_*runMode0_*.h5; do
        [ -e "$f" ] || break
        [ -n "$TTI0_ONLY" ] && case "$f" in *TTI0.h5) ;; *) continue ;; esac
        found_h5=1
        reference_file="$reference_dir/$(basename "$f")"
        VERIFY_TOTAL=$((VERIFY_TOTAL + 1))
        if [ ! -f "$reference_file" ]; then
            echo "ERROR: no matching zero-pathloss reference for $f"
            VERIFY_FAIL=$((VERIFY_FAIL + 1))
            continue
        fi
        echo "--- Verify customized CDL angles/pathloss: $f ---"
        if ! "$PYTHON_VERIFY_BIN" "$ANALYZE_CDL_ANGLES" "$f" \
            --reference-h5 "$reference_file" --strict; then
            VERIFY_FAIL=$((VERIFY_FAIL + 1))
        fi
    done
    if [ "$found_h5" -eq 0 ]; then
        echo "ERROR: no customized CDL angle H5 file matched the completed run"
        VERIFY_TOTAL=$((VERIFY_TOTAL + 1))
        VERIFY_FAIL=$((VERIFY_FAIL + 1))
    fi
}

run_custom_cdl_angles() {
    local reference_dir="$OUT_DIR/custom_angle_reference"
    local pathloss_dir="$OUT_DIR/custom_angle_pathloss"
    echo "[CDL angles/pathloss] profile=C cells=1 UEs=8 AOD=-52.5..52.5 ASD=5 pathloss=0..35 dB"
    mkdir -p "$reference_dir" "$pathloss_dir"
    rm -f -- "$reference_dir"/cdlChan_1cell8Ue_2x1_*runMode0_*.h5
    rm -f -- "$pathloss_dir"/cdlChan_1cell8Ue_2x1_*runMode0_*.h5
    (cd "$reference_dir" && "$CDL_EXE" -c 1 -u 8 \
        -t 1 1 1 2 1 -r 1 1 1 1 1 \
        -l 4096 -n "$NTTI" -m 0 -a -d) || return 1
    (cd "$pathloss_dir" && "$CDL_EXE" -c 1 -u 8 \
        -t 1 1 1 2 1 -r 1 1 1 1 1 \
        -l 4096 -n "$NTTI" -m 0 -a -e -d) || return 1
}

run_repeatability_checks() {
    local repeat_dir="$OUT_DIR/repeatability"
    local reference_file repeated_file
    mkdir -p "$repeat_dir"
    rm -f -- "$repeat_dir"/tdlChan_1cell1Ue_4x4_*runMode0_*.h5
    rm -f -- "$repeat_dir"/cdlChan_1cell1Ue_4x4_*runMode0_*.h5

    echo "[Repeatability] regenerate TDL/CDL mode-0 outputs with the same seed"
    (cd "$repeat_dir" && "$TDL_EXE" -P A -S 30 -c 1 -u 1 -t 4 4 -l 4096 -n "$NTTI" -m 0 -d) || return 1
    (cd "$repeat_dir" && "$CDL_EXE" -P A -c 1 -u 1 \
        -t 1 1 1 2 2 -r 1 1 1 2 2 \
        -l 4096 -n "$NTTI" -m 0 -d) || return 1

    for channel in tdl cdl; do
        reference_file=$(find "$OUT_DIR" -maxdepth 1 -type f \
            -name "${channel}Chan_1cell1Ue_4x4_*runMode0_*TTI0.h5" -print -quit)
        repeated_file=$(find "$repeat_dir" -maxdepth 1 -type f \
            -name "${channel}Chan_1cell1Ue_4x4_*runMode0_*TTI0.h5" -print -quit)
        if [ -z "$reference_file" ] || [ -z "$repeated_file" ]; then
            echo "ERROR: missing $channel repeatability H5 output"
            return 1
        fi
        echo "--- Verify ${channel^^} bitwise repeatability ---"
        "$PYTHON_VERIFY_BIN" "$VERIFY_REPEATABILITY" "$reference_file" "$repeated_file" || return 1
    done
}

record_case_result() {
    local result="PASS"
    [ "$2" -eq 0 ] || result="FAIL"
    printf 'CASE_RESULT\ttdl/cdl\t%s\t%s\n' "$1" "$result"
}

run_configs() {
    local TIMEFORMAT case_name failures_before profile
    while read -r c u tdl_tx tdl_rx cdl_tm cdl_tn cdl_tp cdl_rm cdl_rn cdl_rp mode profile; do
        [ -z "$c" ] && continue
        profile="${profile:-A}"
        case_name="[TDL] profile=$profile cells=$c UEs=$u ant=${tdl_tx}x${tdl_rx} mode=$mode"
        printf -v TIMEFORMAT 'CASE_SECONDS\ttdl/cdl\t%s\t%%3R' "$case_name"
        failures_before=$((TDL_FAIL + VERIFY_FAIL))
        time {
            TDL_TOTAL=$((TDL_TOTAL + 1))
            if ! run_tdl "$c" "$u" "$tdl_tx" "$tdl_rx" "$mode" "$profile"; then
                TDL_FAIL=$((TDL_FAIL + 1))
            elif [ "$PYTHON_VERIFY" -eq 1 ]; then
                verify_h5_files TDL "${tdl_tx}x${tdl_rx}" "$c" "$u" "$mode" "$profile"
            fi
        }
        record_case_result "$case_name" "$((TDL_FAIL + VERIFY_FAIL - failures_before))"
        case_name="[CDL] profile=$profile cells=$c UEs=$u tx=$cdl_tm,$cdl_tn,$cdl_tp rx=$cdl_rm,$cdl_rn,$cdl_rp mode=$mode"
        printf -v TIMEFORMAT 'CASE_SECONDS\ttdl/cdl\t%s\t%%3R' "$case_name"
        failures_before=$((CDL_FAIL + VERIFY_FAIL))
        time {
            CDL_TOTAL=$((CDL_TOTAL + 1))
            if ! run_cdl "$c" "$u" "$cdl_tm" "$cdl_tn" "$cdl_tp" "$cdl_rm" "$cdl_rn" "$cdl_rp" "$mode" "$profile"; then
                CDL_FAIL=$((CDL_FAIL + 1))
            elif [ "$PYTHON_VERIFY" -eq 1 ]; then
                nBsAnt=$((cdl_tm * cdl_tn * cdl_tp))
                nUeAnt=$((cdl_rm * cdl_rn * cdl_rp))
                verify_h5_files CDL "${nBsAnt}x${nUeAnt}" "$c" "$u" "$mode" "$profile"
            fi
        }
        record_case_result "$case_name" "$((CDL_FAIL + VERIFY_FAIL - failures_before))"
    done
}
if [ -n "$QUICK" ]; then
    run_configs << 'CONF'
1 1 4 4 1 2 2 1 2 2 0
1 1 4 4 1 2 2 1 2 2 1
2 1 2 2 1 1 2 1 1 2 1
2 2 4 4 1 2 2 1 2 2 0
CONF
else
    run_configs << 'CONF'
1 1 4 4 1 2 2 1 2 2 0
1 1 4 4 1 2 2 1 2 2 1
1 1 4 4 1 2 2 1 2 2 2
1 2 4 4 1 2 2 1 2 2 0
2 1 2 2 1 1 2 1 1 2 1
2 2 4 4 1 2 2 1 2 2 0
2 2 4 4 1 2 2 1 2 2 1
2 2 4 4 1 2 2 1 2 2 2
4 8 2 2 1 1 2 1 1 2 0
4 8 2 2 1 1 2 1 1 2 1
10 100 2 2 1 1 2 1 1 2 0
10 100 2 2 1 1 2 1 1 2 1
10 100 2 2 1 1 2 1 1 2 2
CONF
fi

# One small MIMO case per LOS profile, covering CIR, CFR and processed samples.
run_configs << 'CONF'
1 1 2 2 1 1 2 1 1 2 2 D
1 1 2 2 1 1 2 1 1 2 2 E
CONF

# Keep fixed conformance profiles separate from full profiles with the same name.
run_simplified_tdl() {
    local profile="$1" spread="$2" antennas="$3"
    local OUT_DIR="$OUT_DIR/simplified_${profile}${spread}" TTI0_ONLY=""
    local case_name="[TDL simplified] profile=${profile}${spread} ant=${antennas}x${antennas} mode=2"
    local failures_before=$((TDL_FAIL + VERIFY_FAIL)) TIMEFORMAT
    mkdir -p "$OUT_DIR"
    printf -v TIMEFORMAT 'CASE_SECONDS\ttdl/cdl\t%s\t%%3R' "$case_name"
    time {
        TDL_TOTAL=$((TDL_TOTAL + 1))
        if ! run_tdl 1 1 "$antennas" "$antennas" 2 "$profile" "$spread" simplified; then
            TDL_FAIL=$((TDL_FAIL + 1))
        else
            verify_h5_files TDL "${antennas}x${antennas}" 1 1 2 "$profile"
        fi
    }
    record_case_result "$case_name" "$((TDL_FAIL + VERIFY_FAIL - failures_before))"
}
run_simplified_tdl A 10 2
run_simplified_tdl D 10 2
run_simplified_tdl D 30 8

# Custom K covers negative/zero/positive ratios and both storage precisions.
run_custom_k() {
    local profile="$1" k_factor="$2" precision="$3"
    local OUT_DIR="$OUT_DIR/custom_${profile}_K${k_factor}_FP${precision}"
    local case_name="[TDL/CDL K] profile=$profile K=$k_factor FP$precision"
    local failures_before=$((TDL_FAIL + CDL_FAIL + VERIFY_FAIL))
    mkdir -p "$OUT_DIR"
    TDL_TOTAL=$((TDL_TOTAL + 1))
    if ! run_tdl 1 1 2 2 2 "$profile" 30 full "$k_factor" "$precision"; then
        TDL_FAIL=$((TDL_FAIL + 1))
    else
        verify_h5_files TDL 2x2 1 1 2 "$profile" "$k_factor"
    fi
    CDL_TOTAL=$((CDL_TOTAL + 1))
    if ! run_cdl 1 1 1 2 1 1 2 1 2 "$profile" "$k_factor" "$precision"; then
        CDL_FAIL=$((CDL_FAIL + 1))
    else
        verify_h5_files CDL 2x2 1 1 2 "$profile" "$k_factor"
    fi
    record_case_result "$case_name" "$((TDL_FAIL + CDL_FAIL + VERIFY_FAIL - failures_before))"
}
for profile in D E; do
    for k_factor in -10 0 10; do
        for precision in 32 16; do
            run_custom_k "$profile" "$k_factor" "$precision"
        done
    done
done

# Invalid selections must fail explicitly, including overflow-sized finite K.
while read -r channel profile k_factor pdp; do
    [[ -n "$channel" ]] || continue
    VERIFY_TOTAL=$((VERIFY_TOTAL + 1))
    rejection_args=(-P "$profile" -K "$k_factor" -n 1 -l 64)
    rejection_exe="$CDL_EXE"
    if [[ "$channel" == TDL ]]; then
        rejection_exe="$TDL_EXE"
        [[ "$pdp" != full ]] || rejection_args+=(-a)
        [[ "$pdp" != simplified ]] || rejection_args+=(-S 10)
    fi
    rejection_log="$OUT_DIR/rejected_${channel}_${profile}_${k_factor}_${pdp}.log"
    if "$rejection_exe" "${rejection_args[@]}" >"$rejection_log" 2>&1; then
        echo "ERROR: invalid $channel K-factor configuration was accepted"
        VERIFY_FAIL=$((VERIFY_FAIL + 1))
    elif ! grep -q 'K-factor' "$rejection_log"; then
        echo "ERROR: $channel failed for an unexpected reason; see $rejection_log"
        VERIFY_FAIL=$((VERIFY_FAIL + 1))
    fi
done << 'CONF'
TDL A 0 full
CDL A 0 full
TDL D 0 simplified
TDL D nan full
CDL E inf full
TDL E 1e308 full
CDL D -1e308 full
CONF

# The regular CDL reference reconstruction uses the tabulated profile angles.
# Exercise the customized controls separately and verify the angle schema plus
# per-link CIR attenuation with the independent analyzer.
printf -v TIMEFORMAT 'CASE_SECONDS\ttdl/cdl\t%s\t%%3R' '[CDL angles/pathloss] profile=C cells=1 UEs=8 AOD=-52.5..52.5 ASD=5 pathloss=0..35 dB'
FAILURES_BEFORE=$((CDL_FAIL + VERIFY_FAIL))
time {
    CDL_TOTAL=$((CDL_TOTAL + 1))
    if ! run_custom_cdl_angles; then
        CDL_FAIL=$((CDL_FAIL + 1))
    elif [ "$PYTHON_VERIFY" -eq 1 ]; then
        verify_custom_cdl_angles
    fi
}
record_case_result '[CDL angles/pathloss] profile=C cells=1 UEs=8 AOD=-52.5..52.5 ASD=5 pathloss=0..35 dB' "$((CDL_FAIL + VERIFY_FAIL - FAILURES_BEFORE))"

REPEATABILITY_TOTAL=0
REPEATABILITY_FAIL=0
if [ "$PYTHON_VERIFY" -eq 1 ]; then
    printf -v TIMEFORMAT 'CASE_SECONDS\ttdl/cdl\t%s\t%%3R' '[Repeatability] regenerate TDL/CDL mode-0 outputs with the same seed'
    time {
        REPEATABILITY_TOTAL=1
        if ! run_repeatability_checks; then
            REPEATABILITY_FAIL=1
        fi
    }
    record_case_result '[Repeatability] regenerate TDL/CDL mode-0 outputs with the same seed' "$((REPEATABILITY_FAIL))"
fi

if [ "$PYTHON_VERIFY" -eq 0 ]; then
    echo ""
    echo "Verification skipped - verifier scripts not found."
fi

# Keep manual and CI entry points on the same focused regression suite.
FOCUSED_FAIL=0
printf -v TIMEFORMAT 'CASE_SECONDS\ttdl/cdl\t%s\t%%3R' '[Focused TDL/CDL checks]'
time {
    if ! GPU3GPPCHAN_EXAMPLES_DIR="$BUILD_DIR" "$PYTHON_VERIFY_BIN" -m pytest -q \
        "$FOCUSED_TESTS" --junitxml="$JUNIT_XML"; then
        FOCUSED_FAIL=1
    fi
}
record_case_result '[Focused TDL/CDL checks]' "$FOCUSED_FAIL"

TOTAL_RUNS=$((TDL_TOTAL + CDL_TOTAL))
TOTAL_FAIL=$((TDL_FAIL + CDL_FAIL))
TOTAL_PASS=$((TOTAL_RUNS - TOTAL_FAIL))
VERIFY_PASS=$((VERIFY_TOTAL - VERIFY_FAIL))

echo ""
echo "=============================================="
echo "Summary"
echo "----------------------------------------------"
echo "  TDL runs   : $TDL_TOTAL total, $((TDL_TOTAL - TDL_FAIL)) passed, $TDL_FAIL failed"
echo "  CDL runs   : $CDL_TOTAL total, $((CDL_TOTAL - CDL_FAIL)) passed, $CDL_FAIL failed"
echo "  Verify     : $VERIFY_TOTAL total, $VERIFY_PASS passed, $VERIFY_FAIL failed"
echo "  Repeatable : $REPEATABILITY_TOTAL total, $((REPEATABILITY_TOTAL - REPEATABILITY_FAIL)) passed, $REPEATABILITY_FAIL failed"
echo "  Focused    : 1 suite, $((1 - FOCUSED_FAIL)) passed, $FOCUSED_FAIL failed"
echo "----------------------------------------------"
echo "  All runs   : $TOTAL_RUNS total, $TOTAL_PASS passed, $TOTAL_FAIL failed"
if [ "$TOTAL_RUNS" -gt 0 ]; then
    FAIL_PCT=$((TOTAL_FAIL * 100 / TOTAL_RUNS))
    echo "  Run fail rate  : ${FAIL_PCT}% ($TOTAL_FAIL/$TOTAL_RUNS)"
fi
if [ "$VERIFY_TOTAL" -gt 0 ]; then
    VFAIL_PCT=$((VERIFY_FAIL * 100 / VERIFY_TOTAL))
    echo "  Verify fail rate: ${VFAIL_PCT}% ($VERIFY_FAIL/$VERIFY_TOTAL)"
fi
echo "----------------------------------------------"
echo "  H5 files in: $OUT_DIR"
echo "=============================================="
exit $((TDL_FAIL + CDL_FAIL + VERIFY_FAIL + REPEATABILITY_FAIL + FOCUSED_FAIL))
