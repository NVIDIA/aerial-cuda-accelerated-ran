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

"""Public channel configuration and backend interfaces."""

from .backend import ChannelBackend, ChannelBackendError, get_channel_backend, resolve_backend_name
from .config import Channel
from .model import ChannelDrop, ChannelModel

__all__ = [
    "Channel",
    "ChannelBackend",
    "ChannelBackendError",
    "ChannelDrop",
    "ChannelModel",
    "get_channel_backend",
    "resolve_backend_name",
]
