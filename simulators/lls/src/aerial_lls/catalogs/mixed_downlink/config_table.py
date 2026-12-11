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

"""Compatibility imports for the former DLMIX support-table location.

Author CFG rows in ``config_catalog.py``.  Channel lookup tables used only by
the MATLAB-derived resolver live in ``support_tables.py``.
"""

from .support_tables import CFG as CFG
from .support_tables import MAPS as MAPS
from .support_tables import SUPPORT_TABLES as SUPPORT_TABLES
from .support_tables import TABLES as TABLES
from .support_tables import __all__ as __all__
