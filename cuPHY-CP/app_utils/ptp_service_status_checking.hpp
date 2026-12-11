/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef ptp_service_status_checking_H
#define ptp_service_status_checking_H

#include <ctime>
#include <string>
#include <string_view>

namespace AppUtils
{
    enum class ServiceStatus
    {
        RUNNING_SYNCED,
        RUNNING_UNSYNCED,
        STOPPED,
        ERROR
    };

    /** A PTP syslog line older than this is not fresh enough to trust its RMS. */
    inline constexpr double kSyslogStalenessThresholdSeconds = 1.5;

    /**
     * Parse the timestamp prefix of a syslog line into seconds since the Unix epoch.
     * Fractional seconds are kept. An RFC 3339 offset is converted to UTC.
     * A classic "Mon DD HH:MM:SS" prefix is local time; its year comes from
     * referenceTime, or the previous year when that month is still ahead.
     * @param[in] line Syslog line whose leading timestamp token is parsed.
     * @param[in] referenceTime Clock used for the classic year. An ambiguous fall-back hour uses the occurrence nearer this clock.
     * @param[out] unixSeconds On success, seconds since the Unix epoch, including any fraction.
     * @param[out] wholeSecondsOnly Optional. Set true only for a classic prefix with no fraction.
     * @return true on a valid timestamp prefix; false when the prefix is missing, incomplete, or invalid.
     */
    [[nodiscard]] bool tryParseSyslogTimestamp(std::string_view line, std::time_t referenceTime, double& unixSeconds, bool* wholeSecondsOnly = nullptr);

    /**
     * True when a syslog line's first tag is this service.
     * Accepts "ptp4l:", a PID tag such as "ptp4l[969413]:", and linuxptp's
     * stdout prefix "ptp4l[274225.066]:". A later copy of that prefix inside
     * another service's message is not a match.
     * @param[in] line Syslog line to scan.
     * @param[in] serviceName Tag without a colon or brackets, such as "ptp4l".
     * @return true when the line's first syslog tag is serviceName.
     */
    [[nodiscard]] bool syslogLineHasServiceTag(std::string_view line, std::string_view serviceName);

    /**
     * Age of a parsed log timestamp, in seconds.
     * A classic timestamp records only the whole second, so a line written at
     * N+0.8 is stored as N. Compare that form with whole seconds, matching the
     * previous time_t check: a once-per-second update is not late at N+1.6.
     * @param[in] logUnixSeconds Parsed log time from tryParseSyslogTimestamp.
     * @param[in] nowUnixSeconds Current wall-clock time in the same epoch units.
     * @param[in] wholeSecondsOnly True when the log stamp has no fractional seconds.
     * @return now minus log, using whole seconds when wholeSecondsOnly is true.
     */
    [[nodiscard]] inline double syslogTimestampAgeSeconds(double logUnixSeconds, double nowUnixSeconds, bool wholeSecondsOnly)
    {
        if (wholeSecondsOnly) {
            return static_cast<double>(static_cast<std::time_t>(nowUnixSeconds) - static_cast<std::time_t>(logUnixSeconds));
        }
        return nowUnixSeconds - logUnixSeconds;
    }

    /**
     * True when the log age is in [0, kSyslogStalenessThresholdSeconds].
     * Future-dated lines are rejected so a forged RMS line cannot pass as fresh.
     * @param[in] logUnixSeconds Parsed log time from tryParseSyslogTimestamp.
     * @param[in] nowUnixSeconds Current wall-clock time in the same epoch units.
     * @param[in] wholeSecondsOnly True when the log stamp has no fractional seconds.
     * @return true when the age is non-negative and within the staleness threshold.
     */
    [[nodiscard]] inline bool isSyslogTimestampFresh(double logUnixSeconds, double nowUnixSeconds, bool wholeSecondsOnly = false)
    {
        const double ageSeconds = syslogTimestampAgeSeconds(logUnixSeconds, nowUnixSeconds, wholeSecondsOnly);
        return ageSeconds >= 0.0 && ageSeconds <= kSyslogStalenessThresholdSeconds;
    }

    ServiceStatus checkPtpServiceStatus(const std::string &syslogPath, double rmsThreshold, const std::string &serviceName);
    int checkPtpServiceStatus(const std::string &syslogPath, double ptp4lRmsThreshold = 10.0, double phc2sysRmsThreshold = 10.0);

    /**
     * Get most recent PTP port link down/up event timestamps from syslog (ptp4l or systemd-networkd lines).
     * @param syslogPath Path to the syslog file to scan.
     * @param[out] outLastLinkDownTs On success, set to the timestamp of the most recent link-down event, or (time_t)-1 if none.
     * @param[out] outLastLinkUpTs On success, set to the timestamp of the most recent link-up event, or (time_t)-1 if none.
     * @return void
     */
    void getPtpPortLinkEvents(const std::string& syslogPath, time_t& outLastLinkDownTs, time_t& outLastLinkUpTs);
}

#endif
