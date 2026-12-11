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

"""Legacy facade marker for APIs retained during the migration window.

Ordinary scenario authors should import the curated objects from :mod:`aerial_lls`.
Advanced callers can use :mod:`aerial_lls.authoring`, :mod:`aerial_lls.execution`,
:mod:`aerial_lls.observation`, and :mod:`aerial_lls.runtime` for detailed contracts.  The
broad ``aerial_lls.sim`` facade remains supported for existing compatibility callers
but is not the source of new contracts.
"""

from aerial_lls.sim import __all__ as SIM_COMPATIBILITY_EXPORTS

__all__ = ["SIM_COMPATIBILITY_EXPORTS"]
