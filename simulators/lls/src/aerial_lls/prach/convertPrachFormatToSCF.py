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

"""Translation of ``prach/convertPrachFormatToSCF.m``."""


def convertPrachFormatToSCF(preambleFormat):
    formats = [
        "0",
        "1",
        "2",
        "3",
        "A1",
        "A2",
        "A3",
        "B1",
        "B4",
        "C0",
        "C2",
        "A1/B1",
        "A2/B2",
        "A3/B3",
    ]
    try:
        return formats.index(str(preambleFormat))
    except ValueError as exc:
        raise ValueError("preambleFormat is not supported") from exc
