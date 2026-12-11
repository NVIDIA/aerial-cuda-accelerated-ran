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

import re

_CHANNEL_ORDER = ("PDSCH", "PUSCH", "PRACH", "PDCCH", "CSIRS", "PUCCH", "SSB", "cuMAC")


def _result_status(passed: bool | None) -> str:
    """Distinguish a numerical verdict from an inapplicable check."""
    if passed is None:
        return "NOT_APPLICABLE"
    if passed:
        return "PASS"
    return "FAIL"


def _check_result(check: dict) -> dict:
    """Copy a check's result; unseen checks are not applicable."""
    passed = None
    if check["seen"]:
        passed = check["pass"]
    result = {
        "pass": passed,
        "status": _result_status(passed),
        "errors": list(check["errors"]),
    }
    if "warnings" in check:
        result["warnings"] = list(check["warnings"])
    return result


def _parse_mlbf_mi_line(line: str, check: dict | None) -> dict | None:
    """Accumulate native MI diagnostics, retaining any earlier failure."""
    if "MLBF_MI " not in line and "DLBFW MI reference check:" not in line:
        return check
    if check is None:
        check = {"seen": False, "pass": True, "errors": [], "fallback_seen": False}

    if "NOT_APPLICABLE" in line:
        check["fallback_seen"] = True
        warning = "MLBF MI not applicable: native whole-invocation rZF fallback"
        if warning not in check.setdefault("warnings", []):
            check["warnings"].append(warning)
        return check

    if "MLBF_MI ERROR:" in line or "result=FAIL" in line or "FAILED" in line:
        check["seen"] = True
        check["pass"] = False
        check["errors"].append(line.strip())
    elif "result=PASS" in line or "PASSED" in line:
        check["seen"] = True
    return check


def _merge_pdsch_mi(channels: dict, warnings: dict, mlbf_mi: dict | None) -> dict | None:
    """Preserve both PDSCH subchecks, then combine their numerical verdicts."""
    if mlbf_mi is None:
        return None

    if not mlbf_mi["seen"] and not mlbf_mi["fallback_seen"]:
        mlbf_mi["seen"] = True
        mlbf_mi["pass"] = False
        mlbf_mi["errors"].append("MLBF MI output has no recognized verdict or explicit fallback")

    pdsch = channels.setdefault("PDSCH", {"seen": False, "pass": True, "errors": []})
    checks = {
        "reference": _check_result(pdsch),
        "mlbf_mi": _check_result(mlbf_mi),
    }
    pdsch["seen"] = pdsch["seen"] or mlbf_mi["seen"]
    pdsch["pass"] = pdsch["pass"] and mlbf_mi["pass"]
    pdsch["errors"].extend(mlbf_mi["errors"])

    # A skipped MI check does not skip an observed PDSCH reference check.
    if not pdsch["seen"] and "warnings" in mlbf_mi:
        warnings["PDSCH"] = mlbf_mi["warnings"]
    return checks


def _channel_results(channels: dict, warnings: dict, pdsch_checks: dict | None) -> dict:
    """Format detected channels and attach their channel-specific details."""
    results = {}
    for name in _CHANNEL_ORDER:
        check = channels.get(name)
        if check is None or not (check["seen"] or name in warnings):
            continue

        result = _check_result(check)
        if name == "PDSCH" and pdsch_checks is not None:
            result["checks"] = pdsch_checks
        if name in warnings:
            result["warnings"] = warnings[name]
            # Only the PUSCH FEC-offload warning describes skipped CB/CRC checks.
            if name == "PUSCH":
                result["cb_crc_skipped"] = True
        results[name] = result
    return results


def check_ref_mismatch(lines, cell_count=None):
    """Parse buffer-XX.txt lines for per-channel reference-check errors.

    Channels checked:
      PDSCH  - CRC Error Count, LDPC Error Count, mismatched symbols;
               MLBF MI is reported under checks.mlbf_mi when present
      PUSCH  - Error CBs, Mismatched CBs, MismatchedCRC CBs/TBs;
               explicit FEC-offload skips are warnings, not numerical passes
      PRACH  - "========> Test PASS/FAIL"
      PDCCH  - "PDCCH REFERENCE CHECK: PASSED/FAILED!", "====> TV ... Test PASS/FAIL"
      CSIRS  - "CSIRS REFERENCE CHECK: PASSED/FAILED!"
      PUCCH  - "PUCCH REFERENCE CHECK: PASSED/FAILED!", per-format mismatch counts
      SSB    - "SSB REFERENCE CHECK: PASSED/FAILED!"
      cuMAC  - "cuMAC REFERENCE CHECK at slot N: PASSED/FAILED"

    Returns (passed, details), where passed is True when the detected numerical
    checks pass, False on failure or missing check output, and None when only
    explicit skips are detected. Skipped checks have a NOT_APPLICABLE status
    and a null pass value in details.
    """
    label = f"[ref_check {cell_count} cells]" if cell_count is not None else "[ref_check]"

    # Per-channel state: {channel: {"seen": bool, "pass": bool, "errors": [str]}}
    channels = {}
    warnings = {}
    mlbf_mi = None

    def _ch(name):
        if name not in channels:
            channels[name] = {"seen": False, "pass": True, "errors": []}
        return channels[name]

    for line in lines:
        mlbf_mi = _parse_mlbf_mi_line(line, mlbf_mi)

        # -- PDSCH: CRC errors --
        m = re.search(r"CRC Error Count:\s*(\d+)", line)
        if m:
            ch = _ch("PDSCH")
            ch["seen"] = True
            count = int(m.group(1))
            if count > 0:
                ch["pass"] = False
                ch["errors"].append(f"CRC Error Count: {count}")

        # -- PDSCH: LDPC errors --
        m = re.search(r"LDPC Error Count:\s*(\d+)", line)
        if m:
            ch = _ch("PDSCH")
            ch["seen"] = True
            count = int(m.group(1))
            if count > 0:
                ch["pass"] = False
                ch["errors"].append(f"LDPC Error Count: {count}")

        # -- PDSCH: mismatched symbols --
        if "PDSCH" in line or "PDSCH_TX" in line:
            m = re.search(r"Found\s+(\d+)\s+mismatched symbols", line)
            if m:
                ch = _ch("PDSCH")
                ch["seen"] = True
                count = int(m.group(1))
                if count > 0:
                    ch["pass"] = False
                    ch["errors"].append(f"mismatched symbols: {count}")

        # -- PUSCH: CB / TB errors --
        if "PUSCH_RX" in line or "PUSCH" in line:
            skip = re.search(
                r"\[REF-CHECK\]\[PUSCH\] SKIP CB/CRC: kernelSelOption=([1-9]\d*) \(FEC offloaded",
                line,
            )
            if skip:
                _ch("PUSCH")
                warning = f"CB/CRC check skipped: FEC offloaded (kernelSelOption={skip.group(1)})"
                if warning not in warnings.setdefault("PUSCH", []):
                    warnings["PUSCH"].append(warning)
            m = re.search(r"Error CBs\s+(\d+).*Mismatched CBs\s+(\d+).*MismatchedCRC CBs\s+(\d+)", line)
            if m:
                ch = _ch("PUSCH")
                ch["seen"] = True
                err_cbs = int(m.group(1))
                mis_cbs = int(m.group(2))
                mis_crc_cbs = int(m.group(3))
                if err_cbs > 0:
                    ch["pass"] = False
                    ch["errors"].append(f"Error CBs: {err_cbs}")
                if mis_cbs > 0:
                    ch["pass"] = False
                    ch["errors"].append(f"Mismatched CBs: {mis_cbs}")
                if mis_crc_cbs > 0:
                    ch["pass"] = False
                    ch["errors"].append(f"MismatchedCRC CBs: {mis_crc_cbs}")

            m = re.search(r"MismatchedCRC TBs\s+(\d+)", line)
            if m:
                ch = _ch("PUSCH")
                ch["seen"] = True
                count = int(m.group(1))
                if count > 0:
                    ch["pass"] = False
                    ch["errors"].append(f"MismatchedCRC TBs: {count}")

        # -- PRACH: Test PASS / FAIL --
        if "PRACH_RX" in line or "PRACH" in line:
            if "========> Test PASS" in line:
                _ch("PRACH")["seen"] = True
            if "========> Test FAIL" in line:
                ch = _ch("PRACH")
                ch["seen"] = True
                ch["pass"] = False
                ch["errors"].append("Test FAIL")

        # -- PDCCH: REFERENCE CHECK + TV Test --
        if "PDCCH REFERENCE CHECK: PASSED" in line:
            _ch("PDCCH")["seen"] = True
        if "PDCCH REFERENCE CHECK: FAILED" in line:
            ch = _ch("PDCCH")
            ch["seen"] = True
            ch["pass"] = False
            ch["errors"].append("REFERENCE CHECK FAILED")
        if "PDCCH_TX" in line and "Test PASS" in line:
            _ch("PDCCH")["seen"] = True
        if "PDCCH_TX" in line and "Test FAIL" in line:
            ch = _ch("PDCCH")
            ch["seen"] = True
            ch["pass"] = False
            ch["errors"].append("TV Test FAIL")

        # -- CSIRS: REFERENCE CHECK --
        if "CSIRS REFERENCE CHECK: PASSED" in line:
            _ch("CSIRS")["seen"] = True
        if "CSIRS REFERENCE CHECK: FAILED" in line:
            ch = _ch("CSIRS")
            ch["seen"] = True
            ch["pass"] = False
            ch["errors"].append("REFERENCE CHECK FAILED")

        # -- PUCCH: REFERENCE CHECK + format mismatches --
        if "PUCCH REFERENCE CHECK: PASSED" in line:
            _ch("PUCCH")["seen"] = True
        if "PUCCH REFERENCE CHECK: FAILED" in line:
            ch = _ch("PUCCH")
            ch["seen"] = True
            ch["pass"] = False
            ch["errors"].append("REFERENCE CHECK FAILED")
        m = re.search(r"PUCCH format\s+(\d+):\s+found\s+(\d+)\s+mismatches\s+out of\s+(\d+)", line)
        if m:
            ch = _ch("PUCCH")
            ch["seen"] = True
            fmt, mis, total = m.group(1), int(m.group(2)), int(m.group(3))
            if mis > 0:
                ch["pass"] = False
                ch["errors"].append(f"format {fmt}: {mis}/{total} mismatches")

        # -- SSB: REFERENCE CHECK --
        if "SSB REFERENCE CHECK: PASSED" in line:
            _ch("SSB")["seen"] = True
        if "SSB REFERENCE CHECK: FAILED" in line:
            ch = _ch("SSB")
            ch["seen"] = True
            ch["pass"] = False
            ch["errors"].append("REFERENCE CHECK FAILED")

        # -- cuMAC: REFERENCE CHECK --
        if "cuMAC REFERENCE CHECK" in line:
            if "PASSED" in line:
                _ch("cuMAC")["seen"] = True
            if "FAILED" in line:
                ch = _ch("cuMAC")
                ch["seen"] = True
                ch["pass"] = False
                m_slot = re.search(r"at slot\s+(\d+)", line)
                slot_str = f" at slot {m_slot.group(1)}" if m_slot else ""
                ch["errors"].append(f"REFERENCE CHECK FAILED{slot_str}")

    pdsch_checks = _merge_pdsch_mi(channels, warnings, mlbf_mi)

    # Build summary
    seen_channels = [name for name, st in channels.items() if st["seen"]]
    reported_channels = [name for name, st in channels.items() if st["seen"] or name in warnings]
    failed_channels = [name for name, st in channels.items() if st["seen"] and not st["pass"]]
    all_pass = not failed_channels if seen_channels else None

    status_parts = []
    for name in _CHANNEL_ORDER:
        if name in reported_channels:
            if not channels[name]["seen"]:
                status = "NOT_APPLICABLE"
            else:
                status = "FAIL" if not channels[name]["pass"] else "WARN (CB/CRC skipped)" if name in warnings else "PASS"
            status_parts.append(f"{name}: {status}")

    summary = ", ".join(status_parts) if status_parts else "no channels detected"

    if not reported_channels:
        print(f"{label} FAIL (no channels detected -- check buffer output)")
        return False, {"ref_check_pass": False, "ref_check_status": "FAIL", "ref_check_channels": {}}

    if all_pass is None:
        print(f"{label} NOT_APPLICABLE ({summary})")
    elif all_pass:
        print(f"{label} {'WARN' if warnings else 'PASS'} ({summary})")
    else:
        print(f"{label} FAIL ({summary})")
        for name in _CHANNEL_ORDER:
            if name in channels and channels[name]["seen"] and not channels[name]["pass"]:
                for e in channels[name]["errors"]:
                    print(f"  - {name}: {e}")

    result = {
        "ref_check_pass": all_pass,
        "ref_check_status": _result_status(all_pass),
        "ref_check_channels": _channel_results(channels, warnings, pdsch_checks),
    }
    if warnings:
        result["ref_check_warnings"] = warnings
    return all_pass, result
