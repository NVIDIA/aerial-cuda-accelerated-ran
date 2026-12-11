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

#include <gtest/gtest.h>
#include "yaml.hpp"
#include <limits>

namespace
{
class StringParser final : public yaml::parser
{
public:
    explicit StringParser(const std::string& text)
    {
        yaml_parser_set_input_string(parser_addr(),
            reinterpret_cast<const unsigned char*>(text.data()), text.size());
    }
};

uint64_t checked_value(const std::string& scalar)
{
    const std::string text = "value: " + scalar + "\n";
    StringParser parser(text);
    auto document = parser.next_document();
    const auto node = document.root()["value"];
    return node.as_uint64_checked();
}
}

TEST(YamlCheckedUnsigned, DecimalValuesIncludeLeadingZeroes)
{
    EXPECT_EQ(checked_value("0"), 0U);
    EXPECT_EQ(checked_value("0120"), 120U);
    EXPECT_EQ(checked_value("0048"), 48U);
    EXPECT_EQ(checked_value("+0120"), 120U);
    EXPECT_EQ(checked_value("' 0120'"), 120U);
    EXPECT_EQ(checked_value("18446744073709551615"), std::numeric_limits<uint64_t>::max());
}

TEST(YamlCheckedUnsigned, ExplicitHexadecimalValues)
{
    EXPECT_EQ(checked_value("0x78"), 120U);
    EXPECT_EQ(checked_value("0X78"), 120U);
    EXPECT_EQ(checked_value("+0x78"), 120U);
    EXPECT_EQ(checked_value("0xffffffffffffffff"), std::numeric_limits<uint64_t>::max());
}

TEST(YamlCheckedUnsigned, RejectsMalformedNegativeAndOverflowingValues)
{
    for (const auto* scalar : {"-1", "-0", "-0x1", "null", "abc", "12junk", "1.5", "[]", "{}",
                               "0x", "0x12junk", "0b10", "''", "' '", "+", "'12 '",
                               "18446744073709551616", "0x10000000000000000"})
    {
        SCOPED_TRACE(scalar);
        try
        {
            (void)checked_value(scalar);
            FAIL() << "accepted invalid unsigned value";
        }
        catch (const std::runtime_error& e)
        {
            EXPECT_NE(std::string(e.what()).find("value"), std::string::npos);
        }
    }
}

TEST(YamlCheckedUnsigned, LegacyUnsignedConversionKeepsItsBehavior)
{
    const std::string text = "value: 12junk\n";
    StringParser parser(text);
    auto document = parser.next_document();
    EXPECT_EQ(document.root()["value"].as<unsigned int>(), 12U);
    EXPECT_THROW((void)document.root()["value"].as_uint64_checked(), std::runtime_error);
}
