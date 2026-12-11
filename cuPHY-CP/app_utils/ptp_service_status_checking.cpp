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

#include <iostream>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <cstdlib>
#include <chrono>
#include <cstdint>
#include <ctime>
#include <iomanip>
#include <locale>
#include <cctype>
#include <cstring>
#include <optional>

#include "nv_utils.h"
#include "nvlog_fmt.hpp"

#include "ptp_service_status_checking.hpp"
#include "nvlog.hpp"

using namespace AppUtils;

#define TAG (NVLOG_TAG_BASE_APP_CFG_UTILS + 2) // "APP.UTILS"

/** Sentinel for invalid or missing timestamp. */
static constexpr time_t kInvalidTimestamp = static_cast<time_t>(-1);
/** Max bytes from end of syslog to scan (tail only, for low latency). */
static constexpr long long kMaxSyslogScanBytes = 256LL * 1024;

/* Returns true if line contains needle (case-insensitive). Needle must be lowercase.
 * Uses in-place comparison to avoid allocating a copy. */
static inline bool containsSubstring(const std::string& line, const char* needle) {
    const size_t n = std::strlen(needle);
    if (line.size() < n) return false;
    for (size_t i = 0; i <= line.size() - n; ++i) {
        size_t j = 0;
        for (; j < n && std::tolower(static_cast<unsigned char>(line[i + j])) == needle[j]; ++j) {}
        if (j == n) {
            const size_t end = i + n;
            if (end >= line.size() || !std::isalpha(static_cast<unsigned char>(line[end])))
                return true;
        }
    }
    return false;
}

static bool checkIfLinkDown(const std::string& line) {
    return containsSubstring(line, "link down");
}

static bool checkIfLinkUp(const std::string& line) {
    return containsSubstring(line, "link up");
}

/**
 * True when text is a PID or a monotonic seconds.millis value.
 * @param[in] text Characters between the brackets of a syslog tag.
 * @return true for "969413" or "274225.066".
 */
[[nodiscard]] static bool isSyslogTagNumber(std::string_view text) {
    bool sawDigit = false;
    bool sawDot = false;
    for (const char c : text) {
        if (std::isdigit(static_cast<unsigned char>(c)) != 0) {
            sawDigit = true;
            continue;
        }
        if (c == '.' && !sawDot && sawDigit) {
            sawDot = true;
            sawDigit = false;
            continue;
        }
        return false;
    }
    return sawDigit;
}

/**
 * Ident of one whitespace-delimited syslog tag, if this token is one.
 * Accepts "ptp4l:", "ptp4l[969413]:", and "ptp4l[274225.066]:".
 * @param[in] token One whitespace-delimited field, including its trailing colon.
 * @return The service ident, or empty when the token is not a tag.
 */
[[nodiscard]] static std::optional<std::string_view> syslogTagIdent(std::string_view token) {
    if (token.size() < 2 || token.back() != ':') {
        return std::nullopt;
    }
    const std::string_view body = token.substr(0, token.size() - 1);
    const std::size_t bracket = body.find('[');
    if (bracket == std::string_view::npos) {
        if (body.empty() || body.find(']') != std::string_view::npos) {
            return std::nullopt;
        }
        return body;
    }
    if (bracket == 0 || body.back() != ']') {
        return std::nullopt;
    }
    const std::string_view inside = body.substr(bracket + 1, body.size() - bracket - 2);
    if (!isSyslogTagNumber(inside)) {
        return std::nullopt;
    }
    return body.substr(0, bracket);
}

/**
 * True when a syslog line carries this service's tag.
 * The service is the first tag token on the line, so "otherptp4l[4275]:" and a
 * later "ptp4l[274225.066]:" quoted inside another service's message do not match.
 * Accepts "ptp4l:", "ptp4l[969413]:", and linuxptp's "ptp4l[274225.066]:".
 * @param[in] line Syslog line to scan.
 * @param[in] serviceName Tag without a colon or brackets, such as "ptp4l".
 * @return true when the line's first syslog tag is serviceName.
 */
[[nodiscard]] bool AppUtils::syslogLineHasServiceTag(std::string_view line, std::string_view serviceName) {
    if (serviceName.empty()) {
        return false;
    }
    std::size_t index = 0;
    while (index < line.size()) {
        while (index < line.size() && std::isspace(static_cast<unsigned char>(line[index])) != 0) {
            ++index;
        }
        if (index >= line.size()) {
            break;
        }
        const std::size_t start = index;
        while (index < line.size() && std::isspace(static_cast<unsigned char>(line[index])) == 0) {
            ++index;
        }
        const std::optional<std::string_view> ident = syslogTagIdent(line.substr(start, index - start));
        if (!ident) {
            continue;
        }
        return *ident == serviceName;
    }
    return false;
}

/* Check if syslog line indicates PTP port link down/up (ptp4l or systemd-networkd). */
static void checkPortLinkStatus(const std::string& line, bool& out_is_down, bool& out_is_up) {
    out_is_down = false;
    out_is_up = false;
    const bool has_ptp4l = syslogLineHasServiceTag(line, "ptp4l");
    const bool has_networkd = (line.find("systemd-networkd") != std::string::npos);
    if (has_ptp4l) {
        out_is_down = checkIfLinkDown(line);
        out_is_up = checkIfLinkUp(line);
    }
    if (has_networkd) {
        out_is_down |= checkIfLinkDown(line);
        out_is_up |= checkIfLinkUp(line);
    }
}

/**
 * Read exactly `digits` decimal digits into out.
 * @param[in,out] p Cursor into the timestamp token; advanced on success.
 * @param[in] end One past the last valid character of the token.
 * @param[in] digits Number of digits required.
 * @param[out] out Parsed non-negative integer.
 * @return true when exactly `digits` decimal digits were available.
 */
[[nodiscard]] static bool parseFixedDigits(const char*& p, const char* end, int digits, int& out) {
    if (digits < 0 || end - p < digits) return false;
    int value = 0;
    for (int i = 0; i < digits; ++i) {
        const unsigned char c = static_cast<unsigned char>(*p);
        if (!std::isdigit(c)) return false;
        value = value * 10 + (c - '0');
        ++p;
    }
    out = value;
    return true;
}

/**
 * Digits after the decimal point, as a fraction in [0, 1).
 * At least one digit is required.
 * @param[in,out] p Cursor at the '.' of the fraction; advanced past the digits.
 * @param[in] end One past the last valid character of the token.
 * @param[out] fraction Fractional seconds in [0, 1).
 * @return true when a non-empty digit run follows the decimal point.
 */
[[nodiscard]] static bool parseFractionalSeconds(const char*& p, const char* end, double& fraction) {
    if (p >= end || *p != '.') return false;
    ++p;
    if (p >= end || !std::isdigit(static_cast<unsigned char>(*p))) return false;
    std::int64_t fracValue = 0;
    int fracDigits = 0;
    while (p < end && std::isdigit(static_cast<unsigned char>(*p))) {
        if (fracDigits < 9) {
            fracValue = fracValue * 10 + (*p - '0');
            ++fracDigits;
        }
        ++p;
    }
    double scale = 1.0;
    for (int i = 0; i < fracDigits; ++i) scale *= 10.0;
    fraction = static_cast<double>(fracValue) / scale;
    return true;
}

/**
 * Parse a systemd/rsyslog RFC 3339 prefix such as 2026-11-19T07:29:06.768493+00:00.
 * The offset is applied so the result is UTC. Fractional seconds are kept.
 * @param[in] begin Start of the timestamp token.
 * @param[in] length Length of the timestamp token.
 * @param[out] unixSeconds Seconds since the Unix epoch on success.
 * @return true for a complete, calendar-valid RFC 3339 timestamp.
 */
[[nodiscard]] static bool parseIso8601Timestamp(const char* begin, size_t length, double& unixSeconds) {
    const char* p = begin;
    const char* end = begin + length;
    int year = 0, month = 0, day = 0, hour = 0, min = 0, sec = 0;
    if (!parseFixedDigits(p, end, 4, year) || p >= end || *p++ != '-') return false;
    if (!parseFixedDigits(p, end, 2, month) || p >= end || *p++ != '-') return false;
    if (!parseFixedDigits(p, end, 2, day) || p >= end || *p++ != 'T') return false;
    if (!parseFixedDigits(p, end, 2, hour) || p >= end || *p++ != ':') return false;
    if (!parseFixedDigits(p, end, 2, min) || p >= end || *p++ != ':') return false;
    if (!parseFixedDigits(p, end, 2, sec)) return false;
    if (month < 1 || month > 12 || day < 1 || day > 31 || hour > 23 || min > 59 || sec > 60)
        return false;

    double fraction = 0.0;
    if (p < end && *p == '.') {
        if (!parseFractionalSeconds(p, end, fraction)) return false;
    }

    int offsetSeconds = 0;
    if (p < end && (*p == 'Z' || *p == 'z')) {
        ++p;
    } else if (p < end && (*p == '+' || *p == '-')) {
        const int sign = (*p == '+') ? 1 : -1;
        ++p;
        int offsetHour = 0;
        int offsetMin = 0;
        if (!parseFixedDigits(p, end, 2, offsetHour)) return false;
        if (p < end && *p == ':') ++p;
        if (p < end && std::isdigit(static_cast<unsigned char>(*p))) {
            if (!parseFixedDigits(p, end, 2, offsetMin)) return false;
        }
        if (offsetHour > 23 || offsetMin > 59) return false;
        offsetSeconds = sign * (offsetHour * 3600 + offsetMin * 60);
    }
    if (p != end) return false;

    std::tm tm = {};
    tm.tm_year = year - 1900;
    tm.tm_mon = month - 1;
    tm.tm_mday = day;
    tm.tm_hour = hour;
    tm.tm_min = min;
    tm.tm_sec = sec;
    tm.tm_isdst = 0;
    /* timegm rewrites tm when it normalizes an impossible date such as Feb 30. */
    const int parsedYear = tm.tm_year;
    const int parsedMonth = tm.tm_mon;
    const int parsedDay = tm.tm_mday;
    const int parsedHour = tm.tm_hour;
    const int parsedMin = tm.tm_min;
    const int parsedSec = tm.tm_sec;
    const time_t utc = ::timegm(&tm);
    if (utc == kInvalidTimestamp) return false;
    std::tm check = {};
    if (::gmtime_r(&utc, &check) == nullptr) return false;
    if (check.tm_year != parsedYear || check.tm_mon != parsedMonth || check.tm_mday != parsedDay
        || check.tm_hour != parsedHour || check.tm_min != parsedMin || check.tm_sec != parsedSec) {
        return false;
    }
    unixSeconds = static_cast<double>(utc) - static_cast<double>(offsetSeconds) + fraction;
    return true;
}

/**
 * True when mktime left the civil fields unchanged.
 * A rewrite means the date was impossible or the DST flag did not fit that clock time.
 * @param[in] tm Broken-down time after mktime.
 * @param[in] year tm_year saved before mktime.
 * @param[in] month tm_mon saved before mktime.
 * @param[in] day tm_mday saved before mktime.
 * @param[in] hour tm_hour saved before mktime.
 * @param[in] min tm_min saved before mktime.
 * @param[in] sec tm_sec saved before mktime.
 * @return true when every saved civil field still matches tm.
 */
[[nodiscard]] static bool civilFieldsUnchanged(const std::tm& tm, int year, int month, int day, int hour, int min, int sec) {
    return tm.tm_year == year && tm.tm_mon == month && tm.tm_mday == day
        && tm.tm_hour == hour && tm.tm_min == min && tm.tm_sec == sec;
}

/**
 * Convert one DST interpretation. Empty when mktime rejects it or rewrites the clock.
 * @param[in] tm Local civil time to convert. The caller's value is copied, not changed.
 * @param[in] isdst 0 for standard time, 1 for daylight time.
 * @param[in] year tm_year that must survive mktime.
 * @param[in] month tm_mon that must survive mktime.
 * @param[in] day tm_mday that must survive mktime.
 * @param[in] hour tm_hour that must survive mktime.
 * @param[in] min tm_min that must survive mktime.
 * @param[in] sec tm_sec that must survive mktime.
 * @return The epoch time when the conversion preserves the civil fields; otherwise empty.
 */
[[nodiscard]] static std::optional<time_t> mktimeIfFieldsHold(std::tm tm, int isdst, int year, int month, int day, int hour, int min, int sec) {
    tm.tm_isdst = isdst;
    const time_t converted = mktime(&tm);
    if (converted == kInvalidTimestamp) return std::nullopt;
    if (!civilFieldsUnchanged(tm, year, month, day, hour, min, sec)) return std::nullopt;
    return converted;
}

/**
 * Absolute distance between two epoch times, in seconds.
 * @param[in] stamp Epoch time being measured.
 * @param[in] reference Epoch time to measure from.
 * @return Non-negative second distance between stamp and reference.
 */
[[nodiscard]] static std::int64_t secondsFrom(time_t stamp, time_t reference) {
    const auto delta = static_cast<std::int64_t>(stamp) - static_cast<std::int64_t>(reference);
    return delta < 0 ? -delta : delta;
}

/**
 * Parse a classic syslog prefix such as "Nov 19 07:29:06".
 * There is no year and no zone; the result is local time.
 * The repeated fall-back hour has two valid epochs. The one nearer referenceTime is kept,
 * because a freshness check compares the stamp with that clock.
 * @param[in] line Full syslog line; only the leading three tokens are used.
 * @param[in] referenceTime Supplies the missing year and picks the fall-back hour.
 * @param[out] unixSeconds Seconds since the Unix epoch on success.
 * @return true when the classic prefix is present and convertible.
 */
[[nodiscard]] static bool parseClassicSyslogTimestamp(std::string_view line, std::time_t referenceTime, double& unixSeconds) {
    std::string timestampStr;
    size_t pos = 0;
    for (int i = 0; i < 3 && pos < line.length(); ++i) {
        while (pos < line.length() && std::isspace(static_cast<unsigned char>(line[pos]))) ++pos;
        while (pos < line.length() && !std::isspace(static_cast<unsigned char>(line[pos]))) {
            timestampStr += line[pos++];
        }
        if (i < 2) timestampStr += " ";
    }
    if (timestampStr.empty()) return false;
    std::tm tm = {};
    std::istringstream ss{timestampStr};
    ss.imbue(std::locale::classic());
    ss >> std::get_time(&tm, "%b %d %H:%M:%S");
    if (ss.fail()) return false;
    std::tm local_tm = {};
    if (localtime_r(&referenceTime, &local_tm) != nullptr) {
        tm.tm_year = local_tm.tm_year;
        /* Syslog has no year; if parsed month is ahead of current month, entry is from previous year. */
        if (tm.tm_mon > local_tm.tm_mon)
            tm.tm_year -= 1;
    }
    /* Try both DST flags. tm_isdst=-1 lets mktime pick one side of the repeated
     * fall-back hour, which can be an hour away from the log. A flag that
     * rewrites the clock (Feb 30, or the missing spring-forward hour) is dropped. */
    const int parsedYear = tm.tm_year;
    const int parsedMonth = tm.tm_mon;
    const int parsedDay = tm.tm_mday;
    const int parsedHour = tm.tm_hour;
    const int parsedMin = tm.tm_min;
    const int parsedSec = tm.tm_sec;
    const std::optional<time_t> standardTime = mktimeIfFieldsHold(
        tm, 0, parsedYear, parsedMonth, parsedDay, parsedHour, parsedMin, parsedSec);
    const std::optional<time_t> daylightTime = mktimeIfFieldsHold(
        tm, 1, parsedYear, parsedMonth, parsedDay, parsedHour, parsedMin, parsedSec);
    std::optional<time_t> local;
    if (standardTime && daylightTime && *standardTime != *daylightTime) {
        local = secondsFrom(*standardTime, referenceTime) <= secondsFrom(*daylightTime, referenceTime)
            ? standardTime
            : daylightTime;
    } else if (standardTime) {
        local = standardTime;
    } else if (daylightTime) {
        local = daylightTime;
    } else {
        return false;
    }
    unixSeconds = static_cast<double>(*local);
    return true;
}

/**
 * Dispatch to the RFC 3339 or classic syslog parser for the leading timestamp.
 * @param[in] line Syslog line whose leading timestamp token is parsed.
 * @param[in] referenceTime Clock used for the classic year.
 * @param[out] unixSeconds On success, seconds since the Unix epoch, including any fraction.
 * @param[out] wholeSecondsOnly Optional. Set true only for a classic prefix with no fraction.
 * @return true on a valid timestamp prefix; false otherwise.
 */
[[nodiscard]] bool AppUtils::tryParseSyslogTimestamp(std::string_view line, std::time_t referenceTime, double& unixSeconds, bool* wholeSecondsOnly) {
    size_t pos = 0;
    while (pos < line.size() && std::isspace(static_cast<unsigned char>(line[pos]))) ++pos;
    const size_t start = pos;
    while (pos < line.size() && !std::isspace(static_cast<unsigned char>(line[pos]))) ++pos;
    const bool classic = !(start < pos && std::isdigit(static_cast<unsigned char>(line[start])));
    const bool parsed = classic
        ? parseClassicSyslogTimestamp(line, referenceTime, unixSeconds)
        : parseIso8601Timestamp(line.data() + start, pos - start, unixSeconds);
    if (wholeSecondsOnly != nullptr) {
        *wholeSecondsOnly = parsed && classic;
    }
    return parsed;
}

void AppUtils::getPtpPortLinkEvents(const std::string& syslogPath, time_t& outLastLinkDownTs, time_t& outLastLinkUpTs) {
    outLastLinkDownTs = kInvalidTimestamp;
    outLastLinkUpTs = kInvalidTimestamp;
    try {
        std::ifstream file(syslogPath, std::ios::binary);
        if (!file.is_open()) return;
        file.seekg(0, std::ios::end);
        long long fileSize = file.tellg();
        if (fileSize <= 0) return;

        long long scanStart = (fileSize > kMaxSyslogScanBytes) ? (fileSize - kMaxSyslogScanBytes) : 0;

        std::string line;
        long long pos = fileSize - 1;
        while (pos >= scanStart) {
            file.seekg(pos, std::ios::beg);
            char c;
            if (!file.get(c)) {
                file.clear();
                --pos;
                continue;
            }
            if (c == '\n' || pos == 0) {
                long long lineStart = (pos == 0 ? 0 : pos + 1);
                file.seekg(lineStart, std::ios::beg);
                file.clear();
                if (std::getline(file, line)) {
                    bool is_down = false, is_up = false;
                    checkPortLinkStatus(line, is_down, is_up);
                    if (is_down || is_up) {
                        double unixSeconds = 0.0;
                        const time_t ts = (tryParseSyslogTimestamp(line, std::time(nullptr), unixSeconds)
                                            && unixSeconds >= 0.0)
                            ? static_cast<time_t>(unixSeconds)
                            : kInvalidTimestamp;
                        if (ts != kInvalidTimestamp) {
                            if (is_down && outLastLinkDownTs == kInvalidTimestamp) outLastLinkDownTs = ts;
                            if (is_up && outLastLinkUpTs == kInvalidTimestamp) outLastLinkUpTs = ts;
                            if (outLastLinkDownTs != kInvalidTimestamp && outLastLinkUpTs != kInvalidTimestamp) break;
                        }
                    }
                } else {
                    file.clear();
                }
                pos = (pos == scanStart ? scanStart - 1 : pos - 1);
            } else {
                --pos;
            }
        }
        file.close();
    } catch (const std::exception& e) {
        NVLOGW_FMT(TAG, "getPtpPortLinkEvents failed: {}", e.what());
        /* Leave out* as kInvalidTimestamp (already set above). */
    } catch (...) {
        NVLOGW_FMT(TAG, "getPtpPortLinkEvents failed: unknown exception");
        /* Leave out* as kInvalidTimestamp (already set above). */
    }
}

ServiceStatus AppUtils::checkPtpServiceStatus(const std::string& syslogPath, double rmsThreshold, const std::string& serviceName) {
    try {
        // Validate service name
        if (serviceName != "ptp4l" && serviceName != "phc2sys") {
            throw std::runtime_error("Invalid service name: " + serviceName);
        }

        // Step 1: Check service status
        std::string cmd = "systemctl is-active " + serviceName + ".service > /dev/null 2>&1";
        int systemctlResult = std::system(cmd.c_str());
        bool isRunning = (systemctlResult == 0);

        // if (!isRunning) {
        //     cmd = "busctl get-property org.freedesktop.systemd1 /org/freedesktop/systemd1/unit/" + 
        //           serviceName + "_2eservice org.freedesktop.systemd1.Unit ActiveState 2>/dev/null | grep -q 'active'";
        //     systemctlResult = std::system(cmd.c_str());
        //     isRunning = (systemctlResult == 0);
        //     if (!isRunning) {
        //         NVLOGW_FMT(TAG, "Warning: systemctl and busctl failed for {} , assuming stopped", serviceName);
        //     }
        // }

        if (!isRunning) {
            return ServiceStatus::STOPPED;
        }

        // Step 2: Open syslog file
        std::ifstream file(syslogPath, std::ios::binary);
        if (!file.is_open()) {
            throw std::runtime_error("Unable to open syslog file: " + syslogPath);
        }

        // Check file size
        file.seekg(0, std::ios::end);
        long long fileSize = file.tellg();
        if (fileSize <= 0) {
            file.close();
            throw std::runtime_error("Syslog file is empty or unreadable: " + syslogPath);
        }

        // Step 3: Parse syslog for the latest service RMS using reverse reading
        std::string lastLine;
        long long pos = fileSize - 1;
        std::string line;
        bool found = false;

        while (pos >= 0 && !found) {
            file.seekg(pos, std::ios::beg);
            char c;
            if (!file.get(c)) {
                file.clear();
                --pos;
                continue;
            }

            if (c == '\n' || pos == 0) {
                long long lineStart = (pos == 0 ? 0 : pos + 1);
                file.seekg(lineStart, std::ios::beg);
                file.clear();
                if (std::getline(file, line)) {
                    if (syslogLineHasServiceTag(line, serviceName) && line.find("rms") != std::string::npos) {
                        lastLine = line;
                        found = true;
                    }
                } else {
                    file.clear();
                }
                pos = (pos == 0 ? -1 : pos - 1);
            } else {
                --pos;
            }
        }

        file.close();

        // Step 4: Extract RMS from the last service line
        double rmsValue = -1.0;
        if (!lastLine.empty()) {
            try {
                double logUnixSeconds = 0.0;
                bool wholeSecondsOnly = false;
                if (!tryParseSyslogTimestamp(lastLine, std::time(nullptr), logUnixSeconds, &wholeSecondsOnly)) {
                    throw std::runtime_error("Failed to parse timestamp");
                }
                const double nowUnixSeconds = std::chrono::duration<double>(
                    std::chrono::system_clock::now().time_since_epoch()).count();
                const double timeDiff = syslogTimestampAgeSeconds(logUnixSeconds, nowUnixSeconds, wholeSecondsOnly);
                /* Threshold is above 1s so a log written once per second still counts as fresh. */
                if (!isSyslogTimestampFresh(logUnixSeconds, nowUnixSeconds, wholeSecondsOnly)) {
                    throw std::runtime_error("Log timestamp is more than " + std::to_string(kSyslogStalenessThresholdSeconds) + " seconds old: " + std::to_string(timeDiff) + " seconds");
                }
            } catch (const std::exception& e) {
                throw std::runtime_error("Error parsing timestamp in " + serviceName + " line: (" + lastLine + ") : " + e.what());
            }


            size_t rmsPos = lastLine.find("rms");
            try {
                size_t pos = rmsPos + 3;
                while (pos < lastLine.length() && std::isspace(lastLine[pos])) {
                    ++pos;
                }
                std::string numStr;
                while (pos < lastLine.length() && (std::isdigit(lastLine[pos]) || lastLine[pos] == '.' || lastLine[pos] == '-')) {
                    numStr += lastLine[pos++];
                }
                if (numStr.empty()) {
                    throw std::runtime_error("No number found after 'rms' in " + serviceName + " line: " + lastLine);
                }
                rmsValue = std::stod(numStr);
            } catch (const std::exception& e) {
                throw std::runtime_error("Error parsing " + serviceName + " RMS in line: " + lastLine + ": " + e.what());
            }
        } else {
            NVLOGW_FMT(TAG, "Warning: No {} lines with 'rms' found in {}", serviceName, syslogPath);
            throw std::runtime_error("No " + serviceName + " synchronization data available");
        }

        // Step 5: Determine status
        if (rmsValue < rmsThreshold) {
            return ServiceStatus::RUNNING_SYNCED;
        }
        NVLOGI_FMT(TAG, "{}.service: current rms: {} ns, rmsThreshold {} ns)", serviceName, rmsValue, rmsThreshold);
        return ServiceStatus::RUNNING_UNSYNCED;

    } catch (const std::exception& e) {
        NVLOGW_FMT(TAG, "Error: {} ", e.what());
        return ServiceStatus::ERROR;
    }
}

int AppUtils::checkPtpServiceStatus(const std::string& syslogPath, double ptp4lRmsThreshold, double phc2sysRmsThreshold) {
    int ret1 = -1;
    // Check ptp4l.service
    //ServiceStatus ptp4lStatus = checkPtp4lStatus(syslogPath, ptp4lRmsThreshold);
    ServiceStatus ptp4lStatus = checkPtpServiceStatus(syslogPath, ptp4lRmsThreshold, "ptp4l");
    switch (ptp4lStatus)
    {
    case ServiceStatus::RUNNING_SYNCED:
        NVLOGI_FMT(TAG, "ptp4l.service: running and synchronized (RMS < {} ns)", ptp4lRmsThreshold);
        ret1 = 0;
        break;
    case ServiceStatus::RUNNING_UNSYNCED:
        NVLOGW_FMT(TAG, "ptp4l.service: running but rms larger than threshold (RMS >= {} ns)", ptp4lRmsThreshold);
        break;
    case ServiceStatus::STOPPED:
        NVLOGW_FMT(TAG, "ptp4l.service: stopped");
        break;
    case ServiceStatus::ERROR:
        NVLOGW_FMT(TAG, "ptp4l.service: error checking status");
        break;
    }

    int ret2 = -1;
    // Check phc2sys.service
    // ServiceStatus phc2sysStatus = checkPhc2sysStatus(syslogPath, phc2sysRmsThreshold);
    ServiceStatus phc2sysStatus = checkPtpServiceStatus(syslogPath, phc2sysRmsThreshold, "phc2sys");
    switch (phc2sysStatus)
    {
    case ServiceStatus::RUNNING_SYNCED:
        NVLOGI_FMT(TAG, "phc2sys.service: running and synchronized (RMS < {} ns)", phc2sysRmsThreshold);
        ret2 = 0;
        break;
    case ServiceStatus::RUNNING_UNSYNCED:
        NVLOGW_FMT(TAG, "phc2sys.service: running but rms larger than threshold (RMS >= {} ns)", phc2sysRmsThreshold);
        break;
    case ServiceStatus::STOPPED:
        NVLOGW_FMT(TAG, "phc2sys.service: stopped");
        break;
    case ServiceStatus::ERROR:
        NVLOGW_FMT(TAG, "phc2sys.service: error checking status");
        break;
    }

    return (ret1 || ret2) ? -1 : 0;
}
