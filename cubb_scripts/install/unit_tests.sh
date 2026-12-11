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

# Unit tests for execute_retry_or_die (and related) in includes.sh
# Run: ./unit_tests.sh   or   bash unit_tests.sh

set -e
_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOGFILE=/dev/null
DRYRUN=0
VERBOSE=0
SHOW_TIME=0
PLATFORM="${PLATFORM:-DGX-Spark}"
source "$_SCRIPT_DIR/includes.sh"
LOG_NEEDS_SUDO=0

PASS=0
FAIL=0

assert_eq() {
    local expected="$1"
    local actual="$2"
    local name="${3:-}"
    if [[ "$expected" == "$actual" ]]; then
        echo "  PASS: $name"
        PASS=$((PASS + 1))
        return 0
    else
        echo "  FAIL: $name (expected '$expected', got '$actual')"
        FAIL=$((FAIL + 1))
        return 1
    fi
}

# Stub get_system_status so "fail after all retries" test doesn't dump logs
get_system_status() { :; }

echo "--- execute_retry_or_die: succeed on first try ---"
execute_retry_or_die 3 'exit 0'
assert_eq 0 $? "succeed on first try"

echo "--- execute_retry_or_die: fail twice then succeed (attempts in file) ---"
f=$(mktemp); echo 0 > "$f"
# n=0: fail (exit 1); n=1: fail (exit 1); n=2: succeed (exit 0)
execute_retry_or_die 3 'n=$(cat "$f"); echo $((n+1)) > "$f"; exit $((n < 2))'
assert_eq 0 $? "fail twice then succeed"
assert_eq "3" "$(cat "$f")" "exactly 3 attempts run"
rm -f "$f"

echo "--- execute_retry_or_die: fail all 3 times then exit ---"
exc=0
out=$(bash -c "PLATFORM='${PLATFORM}' source '$_SCRIPT_DIR/includes.sh' 2>/dev/null; LOGFILE=/dev/null; LOG_NEEDS_SUDO=0; get_system_status() { :; }; execute_retry_or_die 3 'exit 1'" 2>&1) || exc=$?
assert_eq 1 $exc "exit code 1 after all retries"
echo "$out" | grep -q "attempt 1/3" && assert_eq 0 0 "log shows attempt 1/3" || ((FAIL++))
echo "$out" | grep -q "attempt 3/3" && assert_eq 0 0 "log shows attempt 3/3" || ((FAIL++))
echo "$out" | grep -q "failed after 3 attempts" && assert_eq 0 0 "log shows failed after 3 attempts" || ((FAIL++))

echo "--- execute_retry_or_die: dry-run does not run command ---"
DRYRUN=1
out=$(execute_retry_or_die 3 'exit 1'; echo "OK")
DRYRUN=0
# Dry-run must not run the command (no "Executing (attempt" line) and must log DRY-RUN
if echo "$out" | grep -q "Executing (attempt"; then
    FAIL=$((FAIL + 1)); echo "  FAIL: dry-run should not run command"
else
    assert_eq 0 0 "dry-run did not run command"
fi
echo "$out" | grep -q "DRY-RUN" && assert_eq 0 0 "dry-run logs DRY-RUN" || { FAIL=$((FAIL+1)); echo "  FAIL: dry-run should log DRY-RUN"; }
echo "$out" | grep -q "OK" && assert_eq 0 0 "dry-run returned and printed OK" || { FAIL=$((FAIL+1)); echo "  FAIL: expected OK in output"; }

echo "--- platform version profiles ---"
VERSIONS_SH="$_SCRIPT_DIR/../../cuPHY-CP/container/versions.sh"
platform_summary() {
    PLATFORM="$1" AERIAL_PLATFORM=linux/arm64 AERIAL_BF3_COUNT=2 bash -c '
        source "$1"
        printf "%s|%s|%s|%s|%s|%s|%s|%s" "$KERNEL_VERSION" "$HUGEPAGES" "$NIC_FW_VERSION" "${BFB_RSHIMS:-}" "$PTP_ROLE_DEFAULT" "$INSTALL_GPU" "$EXPECTED_AERIAL_INTERFACES" "$IRQ_AFFINITY_CPUS"
    ' _ "$VERSIONS_SH"
}
assert_eq "6.17.0-1018-nvidia|32|28.51.1002||client|1|4|0-3" "$(platform_summary DGX-Spark)" "DGX Spark guide profile"
assert_eq "6.17.0-1018-nvidia-64k|48|32.50.1002|0 1|client|1|4|0-3" "$(platform_summary SMC-GraceHopper)" "Grace Hopper guide profile"

echo "--- Grace Hopper BF3 topology selection ---"
bf3_topology() {
    PLATFORM=SMC-GraceHopper AERIAL_PLATFORM=linux/arm64 AERIAL_BF3_COUNT="$1" bash -c '
        source "$1"
        printf "%s|%s|%s" "$NIC_CONFIG_DEVICES" "$BFB_RSHIMS" "$EXPECTED_AERIAL_INTERFACES"
    ' _ "$VERSIONS_SH"
}
assert_eq "/dev/mst/mt41692_pciconf0|0|2" "$(bf3_topology 1)" "one BF3 selects one card, rshim, and two interfaces"
assert_eq "/dev/mst/mt41692_pciconf0 /dev/mst/mt41692_pciconf1|0 1|4" "$(bf3_topology 2)" "two BF3 cards retain the default topology"
for invalid_count in 0 3 invalid; do
    exc=0
    out=$(bf3_topology "$invalid_count" 2>&1) || exc=$?
    assert_eq 1 "$exc" "invalid BF3 count $invalid_count is rejected"
    assert_eq "[ERROR] AERIAL_BF3_COUNT must be 1 or 2 for SMC-GraceHopper" "$out" "invalid count explains accepted values"
done

assert_eq "6.8.0-1058-nvidia-lowlatency|16|32.50.1002|0|client|0|2|0-3" "$(platform_summary Dell-R750)" "Dell R750 guide profile"
assert_eq "6.17.0-1018-nvidia-64k|48|40.97.5572||client|1||0-3" "$(platform_summary MGX-ARC-Pro)" "MGX ARC Pro guide profile"
assert_eq "6.17.0-1018-nvidia-64k|48|40.97.5572||client|1||0-3" "$(platform_summary MGX-ARC-Pro-CR)" "MGX ARC Pro CR guide profile"

echo "--- Dell R750 DMI detection ---"
dmi_dir=$(mktemp -d)
printf 'Dell Inc.' > "$dmi_dir/board_vendor"
printf 'PowerEdge' > "$dmi_dir/product_family"
printf 'PowerEdge R750' > "$dmi_dir/product_name"
printf '0ABC12' > "$dmi_dir/board_name"
detected_platform=$(DMI_PATH="$dmi_dir" AERIAL_PLATFORM=linux/amd64 bash -c '
    unset PLATFORM PLATFORM_ID VERSIONS_SH_LOADED
    source "$1"
    printf "%s" "$PLATFORM"
' _ "$VERSIONS_SH")
assert_eq "Dell-R750" "$detected_platform" "Dell PowerEdge R750 DMI maps to its platform profile"
rm -rf "$dmi_dir"

echo "--- MGX ARC Pro DMI detection ---"
dmi_dir=$(mktemp -d)
printf 'MGX' > "$dmi_dir/product_family"
printf 'QuantaEdge EGN77C-2U' > "$dmi_dir/product_name"
printf 'QuantaEdge EGN77C-2U' > "$dmi_dir/board_name"
detected_platform=$(DMI_PATH="$dmi_dir" AERIAL_PLATFORM=linux/arm64 bash -c '
    unset PLATFORM PLATFORM_ID VERSIONS_SH_LOADED
    source "$1"
    printf "%s" "$PLATFORM"
' _ "$VERSIONS_SH")
assert_eq "MGX-ARC-Pro" "$detected_platform" "MGX ARC Pro DMI maps to its platform profile"
rm -rf "$dmi_dir"

echo "--- MGX ARC Pro CR DMI detection ---"
dmi_dir=$(mktemp -d)
printf 'Quanta Cloud Technology Inc.' > "$dmi_dir/board_vendor"
printf 'MGX' > "$dmi_dir/product_family"
printf 'QuantaEdge EGN77C-2U 3XS7CPB0020' > "$dmi_dir/product_name"
printf 'HPM' > "$dmi_dir/board_name"
detected_platform=$(DMI_PATH="$dmi_dir" AERIAL_PLATFORM=linux/arm64 bash -c '
    unset PLATFORM PLATFORM_ID VERSIONS_SH_LOADED
    source "$1"
    printf "%s" "$PLATFORM"
' _ "$VERSIONS_SH")
assert_eq "MGX-ARC-Pro-CR" "$detected_platform" "MGX ARC Pro CR DMI maps to its platform profile"
rm -rf "$dmi_dir"

echo "--- NIC PSID validation ---"
source "$_SCRIPT_DIR/install_nic_fw.sh"
echo_and_log() { printf '%s\n' "$*"; }
psid_device=$(mktemp)
export NIC_CONFIG_DEVICES="$psid_device"
NIC_PSID=MT_0000000884
test_psid="$NIC_PSID"
sudo() { printf 'PSID: %s\n' "$test_psid"; }
exc=0
out=$(check_nic_psid) || exc=$?
assert_eq 0 "$exc" "matching PSID is accepted"
test_psid=UNSUPPORTED
exc=0
out=$(check_nic_psid) || exc=$?
assert_eq 1 "$exc" "unsupported PSID is rejected"
unlink "$psid_device"
sudo() { echo "unexpected firmware query"; return 1; }
exc=0
out=$(check_nic_psid) || exc=$?
assert_eq 1 "$exc" "missing configured device is rejected"
assert_eq "[ERROR] Expected NIC device not found: $psid_device" "$out" "missing device is reported without querying firmware"
export DRYRUN=1
exc=0
out=$(check_nic_psid) || exc=$?
assert_eq 0 "$exc" "dry-run permits device nodes that do not exist yet"

echo "--- Public NIC firmware download ---"
unset DRYRUN
fw_dir=$(mktemp -d)
fw_src=$(mktemp -d)
printf 'image' > "$fw_src/img.bin"
(cd "$fw_src" && zip -q pub.zip img.bin)
fw_sha=$(sha256sum "$fw_src/pub.zip" | awk '{print $1}')
wget() { local out; while [[ $# -gt 0 ]]; do [[ "$1" == -O ]] && out="$2"; shift; done; cp "$fw_src/pub.zip" "$out"; }
unset NIC_FW_ACCEPT_EULA
exc=0
out=$(fetch_nic_fw_image "$fw_dir/img.bin" "https://example.invalid/pub.zip" "$fw_sha" </dev/null) || exc=$?
assert_eq 1 "$exc" "a non-interactive run without NIC_FW_ACCEPT_EULA does not download"
[[ ! -e "$fw_dir/img.bin" ]]; assert_eq 0 $? "nothing is extracted without the EULA"
assert_eq 1 "$(grep -c 'NIC_FW_ACCEPT_EULA=yes' <<< "$out")" "the refusal names NIC_FW_ACCEPT_EULA=yes"
export NIC_FW_ACCEPT_EULA=yes
exc=0
out=$(fetch_nic_fw_image "$fw_dir/img.bin" "https://example.invalid/pub.zip" "$fw_sha") || exc=$?
assert_eq 0 "$exc" "download succeeds with the EULA accepted and a matching sha256"
assert_eq "image" "$(cat "$fw_dir/img.bin")" "the image is extracted into the firmware directory"
[[ -z "$(ls -A "$fw_dir" | grep '^\.download')" ]]; assert_eq 0 $? "no temporary download file is left"
rm -f "$fw_dir/img.bin"
exc=0
out=$(fetch_nic_fw_image "$fw_dir/img.bin" "https://example.invalid/pub.zip" "0000") || exc=$?
assert_eq 1 "$exc" "a sha256 mismatch is rejected"
[[ ! -e "$fw_dir/img.bin" ]]; assert_eq 0 $? "nothing is extracted after a sha256 mismatch"
exc=0
out=$(fetch_nic_fw_image "$fw_dir/other.bin" "https://example.invalid/pub.zip" "$fw_sha") || exc=$?
assert_eq 1 "$exc" "an image name that is not in the zip is rejected"
[[ -z "$(ls -A "$fw_dir" | grep -v '^img.bin$')" ]]; assert_eq 0 $? "a failed extraction leaves no partial image or temporary file"
exc=0
out=$(fetch_nic_fw_image "$fw_dir/img.bin" "https://example.invalid/pub.zip" "") || exc=$?
assert_eq 1 "$exc" "a missing sha256 is rejected"
unset -f wget
spark_url=$(PLATFORM=DGX-Spark bash -c 'source "$1"; printf "%s|%s" "$NIC_FW_URL_NVD0000000087" "$NIC_FW_SHA256_NVD0000000087"' _ "$VERSIONS_SH")
assert_eq "https://www.mellanox.com/downloads/firmware/fw-ConnectX7-rel-28_51_1002-cx7_P4242_HORIZON_PK_Ax-UEFI-14.43.19-FlexBoot-3.9.101.signed.bin.zip|4bec6efb4e21c05f2cecc2954a76150481fffdffb9be2c2e57f355540fef67f3" "$spark_url" "Spark profile names the public download and its sha256"
arc_url=$(PLATFORM=MGX-ARC-Pro bash -c 'source "$1"; printf "%s" "${NIC_FW_URL_NVD0000000141:-}"' _ "$VERSIONS_SH")
assert_eq "" "$arc_url" "MGX ARC Pro images stay in the bundle"
rm -rf "$fw_dir" "$fw_src"

echo "--- second NIC clock (phc2sys_2nd) ---"
# ethtool and ip are replaced by stubs that read PHC_MAP ("port=clock ..."; clock "none" means no PHC)
stub_dir=$(mktemp -d)
cat > "$stub_dir/ethtool" << 'STUB'
#!/bin/bash
for entry in $PHC_MAP; do
    [[ "${entry%%=*}" == "$2" ]] && { echo "PTP Hardware Clock: ${entry#*=}"; exit 0; }
done
exit 1
STUB
cat > "$stub_dir/ip" << 'STUB'
#!/bin/bash
n=1
for entry in $PHC_MAP; do
    echo "$n: ${entry%%=*}: <BROADCAST,MULTICAST,UP,LOWER_UP> mtu 1500"
    n=$((n + 1))
done
STUB
chmod +x "$stub_dir/ethtool" "$stub_dir/ip"

second_phc_port() {
    # $1 - PHC_MAP, $2 - PTP port, $3 - AERIAL_FH_INTERFACES (may be empty)
    PATH="$stub_dir:$PATH" PHC_MAP="$1" PTP_INTERFACE="$2" AERIAL_FH_INTERFACES="$3" bash -c '
        source <(sed -n "/^phc_index() {/,/^}/p; /^find_second_phc_interface() {/,/^}/p" "$1")
        find_second_phc_interface
        printf "%s" "$PHC2_INTERFACE"
        [[ -n $SHOW_COMPLETE ]] && printf "|%s" "$PHC2_SEARCH_COMPLETE"
        true
    ' _ "$_SCRIPT_DIR/install_services.sh"
}
assert_eq "|1" "$(SHOW_COMPLETE=1 second_phc_port 'aerial00=1 aerial01=1' aerial00 '')" "one NIC: the search is complete"
assert_eq "|0" "$(SHOW_COMPLETE=1 second_phc_port 'aerial00=1 aerial02=none' aerial00 '')" "a port whose clock cannot be read: the search is incomplete"
assert_eq "|0" "$(SHOW_COMPLETE=1 second_phc_port 'aerial00=none aerial02=2' aerial00 '')" "PTP port whose clock cannot be read: the search is incomplete"
assert_eq "|0" "$(SHOW_COMPLETE=1 second_phc_port 'eth0=1' eth0 '')" "no aerial0* ports found: the search is incomplete"
assert_eq "aerial02" "$(second_phc_port 'aerial00=1 aerial01=1 aerial02=2 aerial03=2' aerial00 '')" "two NICs: first port of the second NIC"
assert_eq "" "$(second_phc_port 'aerial00=1 aerial01=1' aerial00 '')" "one NIC: no second clock"
assert_eq "" "$(second_phc_port 'aerial00=1 aerial01=1 aerial02=2 aerial03=2' aerial00 'aerial00 aerial01')" "FH ports on one NIC: no second clock"
assert_eq "aerial02" "$(second_phc_port 'aerial00=1 aerial01=1 aerial02=2 aerial03=2' aerial01 '')" "second NIC found from the other port of the PTP NIC"
assert_eq "" "$(second_phc_port 'aerial00=none aerial02=2' aerial00 '')" "PTP port without a clock: no second clock"

second_phc_unit() {
    # $1 - PHC2_INTERFACE; prints the generated phc2sys_2nd unit
    PATH="$stub_dir:$PATH" PTP_INTERFACE=aerial00 PHC2_INTERFACE="$1" bash -c '
        LOGFILE=/dev/null DRYRUN=0 VERBOSE=0 SHOW_TIME=0 PLATFORM=DGX-Spark
        source "$2/includes.sh"
        LOG_NEEDS_SUDO=0
        source <(sed -n "/^write_phc2sys_unit() {/,/^}/p; /^create_phc2sys_service() {/,/^}/p" "$2/install_services.sh")
        write_file() { cat; }
        create_phc2sys_service
    ' _ "" "$_SCRIPT_DIR" 2>/dev/null || true
}
unit_text=$(second_phc_unit aerial02)
echo "$unit_text" | grep -q '^ExecStart=/bin/sh -c "/usr/sbin/phc2sys -s aerial00 -c aerial02 -n 24 -O 0 -R 256 -u 256"$' \
    && assert_eq 0 0 "phc2sys_2nd synchronizes the clock of aerial02 to the clock of aerial00" \
    || { FAIL=$((FAIL + 1)); echo "  FAIL: phc2sys_2nd ExecStart"; }
assert_eq 0 "$(echo "$unit_text" | grep -c '^After=.*phc2sys')" "phc2sys_2nd does not wait for the system clock service"
assert_eq 1 "$(echo "$unit_text" | grep -c '^Description=Synchronize the PHC of the 2nd NIC to the PHC of the 1st NIC$')" "phc2sys_2nd description"
assert_eq 0 "$(second_phc_unit '' | grep -c 'phc2sys_2nd')" "no phc2sys_2nd unit without a second clock"
assert_eq 1 "$(second_phc_unit '' | grep -c '^ExecStart=/bin/sh -c "/usr/sbin/phc2sys -s aerial00 -c CLOCK_REALTIME ')" "phc2sys unit is unchanged"

stale_unit_commands=$(PATH="$stub_dir:$PATH" PTP_INTERFACE=aerial00 PHC2_INTERFACE="" bash -c '
    LOGFILE=/dev/null DRYRUN=0 VERBOSE=0 SHOW_TIME=0 PLATFORM=DGX-Spark
    source "$1/includes.sh"
    LOG_NEEDS_SUDO=0
    source <(sed -n "/^phc2sys_2nd_installed() {/,/^}/p; /^write_phc2sys_unit() {/,/^}/p; /^create_phc2sys_service() {/,/^}/p" "$1/install_services.sh")
    write_file() { cat > /dev/null; }
    phc2sys_2nd_installed() { true; }
    execute() { echo "execute $*"; }
    PHC2_SEARCH_COMPLETE=1
    create_phc2sys_service
' _ "$_SCRIPT_DIR" 2>/dev/null | grep '^execute' || true)
assert_eq "execute sudo systemctl disable --now phc2sys_2nd.service
execute sudo rm -f /etc/systemd/system/phc2sys_2nd.service
execute sudo systemctl daemon-reload" "$stale_unit_commands" "an old phc2sys_2nd unit is removed when no second clock is found"
assert_eq 0 "$(PATH="$stub_dir:$PATH" PTP_INTERFACE=aerial00 PHC2_INTERFACE="" bash -c '
    LOGFILE=/dev/null DRYRUN=0 VERBOSE=0 SHOW_TIME=0 PLATFORM=DGX-Spark
    source "$1/includes.sh"
    LOG_NEEDS_SUDO=0
    source <(sed -n "/^write_phc2sys_unit() {/,/^}/p; /^create_phc2sys_service() {/,/^}/p" "$1/install_services.sh")
    write_file() { cat > /dev/null; }
    phc2sys_2nd_installed() { true; }
    execute() { echo "execute $*"; }
    PHC2_SEARCH_COMPLETE=0
    create_phc2sys_service
' _ "$_SCRIPT_DIR" 2>/dev/null | grep -c '^execute' || true)" "an old phc2sys_2nd unit is kept when the clocks could not all be read"

# check_ptp_sync with the service checks replaced by stubs that record what they are asked to check
ptp_sync_checks() {
    # $1 - PTP role, $2 - phc2sys_2nd installed (0/1); prints one line per check
    PTP_ROLE="$1" SECOND_INSTALLED="$2" bash -c '
        LOGFILE=/dev/null DRYRUN=0 VERBOSE=0 SHOW_TIME=0 PLATFORM=DGX-Spark
        source "$1/includes.sh"
        LOG_NEEDS_SUDO=0
        source <(sed -n "/^check_service_running() {/,/^}/p; /^check_ptp_sync() {/,/^}/p" "$1/install_services.sh")
        systemctl() { [[ "$1" == show ]] && echo "now"; return 0; }
        get_service_logs() { echo "logs"; }
        check_service_timing_values() { echo "timing $1 rms<$3"; }
        check_ptp4l_grandmaster_role() { echo "grandmaster"; }
        check_ptp4l_master_selection() { echo "selection"; }
        phc2sys_2nd_installed() { [[ "$SECOND_INSTALLED" == 1 ]]; }
        FAILED=0
        check_ptp_sync
    ' _ "$_SCRIPT_DIR" 2>/dev/null | sed -n -E 's/.*\] ([a-z0-9_]+) service is running since.*/running \1/p; /^(timing|grandmaster)/p' || true
}
assert_eq "running ptp4l
timing ptp4l rms<100
running phc2sys
timing phc2sys rms<50" "$(ptp_sync_checks client 0)" "client: ptp4l and phc2sys are checked"
assert_eq "running ptp4l
timing ptp4l rms<100
running phc2sys
timing phc2sys rms<50
running phc2sys_2nd
timing phc2sys_2nd rms<100" "$(ptp_sync_checks client 1)" "client: phc2sys_2nd is also checked when installed"
assert_eq "running ptp4l
grandmaster
running phc2sys" "$(ptp_sync_checks master 0)" "master: ptp4l and phc2sys are checked"
assert_eq "running ptp4l
grandmaster
running phc2sys
running phc2sys_2nd
timing phc2sys_2nd rms<100" "$(ptp_sync_checks master 1)" "master: phc2sys_2nd is also checked when installed"

# A phc2sys_2nd that is out of limits fails the check
failed_flag=$(bash -c '
    LOGFILE=/dev/null DRYRUN=0 VERBOSE=0 SHOW_TIME=0 PLATFORM=DGX-Spark PTP_ROLE=client
    source "$1/includes.sh"
    LOG_NEEDS_SUDO=0
    source <(sed -n "/^check_service_running() {/,/^}/p; /^check_ptp_sync() {/,/^}/p" "$1/install_services.sh")
    systemctl() { [[ "$1" == show ]] && echo "now"; return 0; }
    get_service_logs() { echo "logs"; }
    check_service_timing_values() { [[ "$1" == phc2sys_2nd ]] && { FAILED=1; return 1; }; return 0; }
    check_ptp4l_master_selection() { :; }
    phc2sys_2nd_installed() { true; }
    FAILED=0
    check_ptp_sync > /dev/null
    echo "FAILED=$FAILED"
' _ "$_SCRIPT_DIR" 2>/dev/null | tail -1)
assert_eq "FAILED=1" "$failed_flag" "client: phc2sys_2nd out of limits fails the check"
rm -rf "$stub_dir"

echo ""
echo "Result: $PASS passed, $FAIL failed"
[[ $FAIL -eq 0 ]]
