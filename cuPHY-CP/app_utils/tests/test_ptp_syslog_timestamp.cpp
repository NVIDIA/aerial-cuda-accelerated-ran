/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include "ptp_service_status_checking.hpp"

#include <gtest/gtest.h>

#include <cstdlib>
#include <ctime>
#include <optional>
#include <string>

namespace
{

/* Classic timestamps are local time. Pin the process to UTC so the expected
 * epoch values below do not depend on the host zone. */
class SyslogTimestampTest : public ::testing::Test
{
protected:
    /** Pin TZ=UTC for classic local-time parsing. */
    void SetUp() override
    {
        const char* existing = std::getenv("TZ");
        if (existing != nullptr) {
            savedTz_ = existing;
        }
        ASSERT_EQ(::setenv("TZ", "UTC", 1), 0);
        ::tzset();
    }

    /** Restore the previous TZ value. */
    void TearDown() override
    {
        if (savedTz_) {
            ASSERT_EQ(::setenv("TZ", savedTz_->c_str(), 1), 0);
        } else {
            ASSERT_EQ(::unsetenv("TZ"), 0);
        }
        ::tzset();
    }

    std::optional<std::string> savedTz_;
};

/* 2026-11-20 00:00:00 UTC. November, so a November classic stamp stays in 2026. */
constexpr std::time_t kNovember2026 = 1795132800;
/* 2026-01-15 00:00:00 UTC. A December classic stamp is then the previous year. */
constexpr std::time_t kJanuary2026 = 1768435200;
/* 2026-12-15 12:00:00 UTC. July and January classic stamps both stay in 2026. */
constexpr std::time_t kDecember2026 = 1797336000;
/* 2026-11-19 07:29:06 UTC. */
constexpr double kSampleUtc = 1795073346.0;
constexpr double kSampleFraction = 0.768493;

/**
 * Parse a syslog line and assert success.
 * @return The parsed Unix epoch seconds, including any fraction.
 */
[[nodiscard]] double parsed(std::string_view line, std::time_t referenceTime)
{
    double unixSeconds = -1.0;
    EXPECT_TRUE(AppUtils::tryParseSyslogTimestamp(line, referenceTime, unixSeconds)) << line;
    return unixSeconds;
}

} // namespace

TEST_F(SyslogTimestampTest, ClassicTimestampUsesLocalTimeAndReferenceYear)
{
    EXPECT_NEAR(parsed("Nov 19 07:29:06 aerial-smc-09 ptp4l: rms 2", kNovember2026), kSampleUtc, 1e-6);
    EXPECT_NEAR(parsed("Dec 31 23:59:59 host ptp4l: link down", kJanuary2026), 1767225599.0, 1e-6);
}

TEST_F(SyslogTimestampTest, ClassicSummerStampKeepsItsHourWhenReferenceIsWinter)
{
    /* US DST rule, no zoneinfo file required. December is standard time, so a
     * copied isdst would move July 12:00 to 13:00. The reference is December,
     * after July, so the classic year stays 2026. 2026-07-15 12:00 PDT is 19:00 UTC. */
    ASSERT_EQ(::setenv("TZ", "PST8PDT,M3.2.0/2,M11.1.0/2", 1), 0);
    ::tzset();
    EXPECT_NEAR(parsed("Jul 15 12:00:00 host ptp4l: rms 2", kDecember2026), 1784142000.0, 1e-6);
    EXPECT_NEAR(parsed("Jan 15 12:00:00 host ptp4l: rms 2", kDecember2026), 1768507200.0, 1e-6);

    double unixSeconds = 42.0;
    EXPECT_FALSE(AppUtils::tryParseSyslogTimestamp(
        "Feb 30 07:29:06 host ptp4l: rms 2", kDecember2026, unixSeconds));
    EXPECT_DOUBLE_EQ(unixSeconds, 42.0);
}

TEST_F(SyslogTimestampTest, ClassicFallbackHourUsesTheOccurrenceNearestTheReference)
{
    /* 2026-11-01 01:30 happens twice: 08:30 UTC (PDT) and 09:30 UTC (PST).
     * 2026-11-01 03:00 exists only as PST (11:00 UTC). 02:30 does not exist. */
    ASSERT_EQ(::setenv("TZ", "PST8PDT,M3.2.0/2,M11.1.0/2", 1), 0);
    ::tzset();
    constexpr std::time_t kFirstOccurrence = 1793521800;
    constexpr std::time_t kSecondOccurrence = 1793525400;
    EXPECT_NEAR(parsed("Nov 1 01:30:00 host ptp4l: rms 2", kFirstOccurrence), static_cast<double>(kFirstOccurrence), 1e-6);
    EXPECT_NEAR(parsed("Nov 1 01:30:00 host ptp4l: rms 2", kSecondOccurrence), static_cast<double>(kSecondOccurrence), 1e-6);
    EXPECT_NEAR(parsed("Nov 1 03:00:00 host ptp4l: rms 2", 1793530800), 1793530800.0, 1e-6);

    double unixSeconds = 42.0;
    EXPECT_FALSE(AppUtils::tryParseSyslogTimestamp(
        "Mar 8 02:30:00 host ptp4l: rms 2", 1773000000, unixSeconds));
    EXPECT_DOUBLE_EQ(unixSeconds, 42.0);
}

TEST_F(SyslogTimestampTest, FractionalSecondsAndOffsets)
{
    constexpr double expected = kSampleUtc + kSampleFraction;
    EXPECT_NEAR(parsed("2026-11-19T07:29:06.768493+00:00 aerial-smc-09 ptp4l: rms 2", kNovember2026),
        expected, 1e-6);
    EXPECT_NEAR(parsed("2026-11-19T07:29:06.768493Z", kNovember2026), expected, 1e-6);
    /* +08:00 is 8 hours ahead of UTC. */
    EXPECT_NEAR(parsed("2026-11-19T07:29:06.768493+08:00 host ptp4l: rms 2", kNovember2026),
        expected - 8 * 3600, 1e-6);
    /* -05:00 is 5 hours behind UTC. */
    EXPECT_NEAR(parsed("2026-11-19T07:29:06.768493-05:00 host phc2sys: rms 7", kNovember2026),
        expected + 5 * 3600, 1e-6);
}

TEST_F(SyslogTimestampTest, ClassicWholeSecondStampAllowsTheMissingFraction)
{
    /* Written at N+0.8 and recorded as N. A check at N+1.6 is 0.8s later, and the
     * next once-per-second line is not due yet. Exact subtraction sees 1.6s and
     * would fail the 1.5s threshold; the whole-second age is 1s. */
    const double logUnixSeconds = parsed("Nov 19 07:29:06 host ptp4l: rms 2", kNovember2026);
    bool wholeSecondsOnly = false;
    double parsedSeconds = 0.0;
    ASSERT_TRUE(AppUtils::tryParseSyslogTimestamp(
        "Nov 19 07:29:06 host ptp4l: rms 2", kNovember2026, parsedSeconds, &wholeSecondsOnly));
    EXPECT_TRUE(wholeSecondsOnly);
    EXPECT_NEAR(parsedSeconds, logUnixSeconds, 1e-6);

    const double nowUnixSeconds = kSampleUtc + 1.6;
    EXPECT_GT(nowUnixSeconds - logUnixSeconds, AppUtils::kSyslogStalenessThresholdSeconds);
    EXPECT_TRUE(AppUtils::isSyslogTimestampFresh(logUnixSeconds, nowUnixSeconds, true));
    EXPECT_FALSE(AppUtils::isSyslogTimestampFresh(logUnixSeconds, kSampleUtc + 2.0, true));

    wholeSecondsOnly = true;
    ASSERT_TRUE(AppUtils::tryParseSyslogTimestamp(
        "2026-11-19T07:29:06.768493+00:00 ptp4l: rms 2", kNovember2026, parsedSeconds, &wholeSecondsOnly));
    EXPECT_FALSE(wholeSecondsOnly);
}

TEST_F(SyslogTimestampTest, FractionalSecondsStayInsideTheStalenessWindow)
{
    /* Log 07:29:06.768493, check at 07:29:08.05. The age is about 1.28s.
     * Truncating both to whole seconds yields 2s and would fail the 1.5s threshold. */
    const double logUnixSeconds = parsed("2026-11-19T07:29:06.768493+00:00 ptp4l: rms 2", kNovember2026);
    const double nowUnixSeconds = kSampleUtc + 2.05;
    EXPECT_NEAR(nowUnixSeconds - logUnixSeconds, 1.281507, 1e-6);
    EXPECT_TRUE(AppUtils::isSyslogTimestampFresh(logUnixSeconds, nowUnixSeconds));

    const double truncatedAge = static_cast<double>(static_cast<std::time_t>(nowUnixSeconds) - static_cast<std::time_t>(logUnixSeconds));
    EXPECT_GT(truncatedAge, AppUtils::kSyslogStalenessThresholdSeconds);
}

TEST_F(SyslogTimestampTest, FutureDatedLinesAreNotFresh)
{
    const double logUnixSeconds = kSampleUtc + 10.0;
    EXPECT_FALSE(AppUtils::isSyslogTimestampFresh(logUnixSeconds, kSampleUtc));
    EXPECT_FALSE(AppUtils::isSyslogTimestampFresh(logUnixSeconds, kSampleUtc, true));
}

TEST(SyslogServiceTag, AcceptsPlainAndPidTags)
{
    EXPECT_TRUE(AppUtils::syslogLineHasServiceTag("Nov 19 07:29:06 host ptp4l: rms 2", "ptp4l"));
    EXPECT_TRUE(AppUtils::syslogLineHasServiceTag("Nov 19 07:29:06 host ptp4l[4275]: rms 2", "ptp4l"));
    EXPECT_TRUE(AppUtils::syslogLineHasServiceTag("Nov 19 07:29:06 host phc2sys[12]: rms 7", "phc2sys"));
    EXPECT_FALSE(AppUtils::syslogLineHasServiceTag("Nov 19 07:29:06 host ptp4l[4275]: rms 2", "phc2sys"));
    EXPECT_FALSE(AppUtils::syslogLineHasServiceTag("Nov 19 07:29:06 host ptp4l[abc]: rms 2", "ptp4l"));
    EXPECT_FALSE(AppUtils::syslogLineHasServiceTag("Nov 19 07:29:06 host ptp4l rms 2", "ptp4l"));
}

TEST(SyslogServiceTag, AcceptsJournalPidAndSyslogFormats)
{
    /* stdout captured by the journal: tag is name[pid], body repeats name[monotonic]. */
    constexpr std::string_view kJournalPtp4l =
        "2026-11-20T08:28:16.154563+00:00 aerial-k1rf-evt-02 ptp4l[969413]: ptp4l[274225.066]: rms    2 max    6 freq     -2 +/-   4 delay   271 +/-   1";
    constexpr std::string_view kJournalPhc2sys =
        "2026-11-20T08:28:15.766173+00:00 aerial-k1rf-evt-02 phc2sys[993845]: phc2sys[274224.678]: CLOCK_REALTIME rms    8 max   19 freq -10456 +/-  30 delay   541 +/-   9";
    /* syslog() path: tag is the bare name, body starts with [monotonic]. */
    constexpr std::string_view kSyslogPtp4l =
        "2026-11-15T00:00:20.223983+00:00 aerial-mgx-evt-01 ptp4l: [1061637.995] rms    2 max    5 freq     +1 +/-  10 delay  -115 +/-   0";
    constexpr std::string_view kSyslogPhc2sys =
        "2026-11-15T00:00:20.286498+00:00 aerial-mgx-evt-01 phc2sys: [1061638.058] CLOCK_REALTIME rms    8 max   21 freq  -8237 +/-  36 delay   544 +/-   2";

    EXPECT_TRUE(AppUtils::syslogLineHasServiceTag(kJournalPtp4l, "ptp4l"));
    EXPECT_TRUE(AppUtils::syslogLineHasServiceTag(kJournalPhc2sys, "phc2sys"));
    EXPECT_FALSE(AppUtils::syslogLineHasServiceTag(kJournalPtp4l, "phc2sys"));
    EXPECT_FALSE(AppUtils::syslogLineHasServiceTag(kJournalPhc2sys, "ptp4l"));

    EXPECT_TRUE(AppUtils::syslogLineHasServiceTag(kSyslogPtp4l, "ptp4l"));
    EXPECT_TRUE(AppUtils::syslogLineHasServiceTag(kSyslogPhc2sys, "phc2sys"));
    EXPECT_FALSE(AppUtils::syslogLineHasServiceTag(kSyslogPtp4l, "phc2sys"));
    EXPECT_FALSE(AppUtils::syslogLineHasServiceTag(kSyslogPhc2sys, "ptp4l"));

    EXPECT_TRUE(AppUtils::syslogLineHasServiceTag("ptp4l[274225.066]: rms 2", "ptp4l"));
    EXPECT_FALSE(AppUtils::syslogLineHasServiceTag("ptp4l[274225.]: rms 2", "ptp4l"));
    EXPECT_TRUE(AppUtils::syslogLineHasServiceTag("host ptp4l[4275]: rms 2", "ptp4l"));
    EXPECT_FALSE(AppUtils::syslogLineHasServiceTag("otherptp4l[4275]: rms 2", "ptp4l"));
    EXPECT_FALSE(AppUtils::syslogLineHasServiceTag(
        "phc2sys[993845]: quoted ptp4l[274225.066]: rms 2", "ptp4l"));
}

TEST_F(SyslogTimestampTest, IncompleteInputsAreRejected)
{
    const std::string_view lines[] = {
        "",
        "not a timestamp",
        "Nov 19",
        "2",
        "2026-11-19",
        "2026-11-19T07:29",
        "2026-11-19T07:29:06.",
        "2026-11-19T07:29:06.768493+",
        "2026-11-19T07:29:06.768493+00:00junk",
        "2026-13-19T07:29:06Z",
        "2026-02-30T07:29:06Z",
        "Feb 30 07:29:06 host ptp4l: rms 2",
    };
    for (const std::string_view line : lines) {
        double unixSeconds = 42.0;
        EXPECT_FALSE(AppUtils::tryParseSyslogTimestamp(line, kNovember2026, unixSeconds)) << line;
        EXPECT_DOUBLE_EQ(unixSeconds, 42.0) << line;
    }
}
