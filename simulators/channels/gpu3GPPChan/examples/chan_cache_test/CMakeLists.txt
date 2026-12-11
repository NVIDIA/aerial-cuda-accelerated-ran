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

# Regression test: the fast-fading channel cache must be invalidated by reset()
# and by a failed generation, so run() at the same timestamp regenerates.
set(SOURCES chan_cache_test.cpp dummy.cu)
add_executable(chan_cache_test ${SOURCES})
target_link_libraries(chan_cache_test PRIVATE gpu3gppchan)
add_test(NAME gpu3gppchan_chan_cache_test COMMAND chan_cache_test)
set_tests_properties(gpu3gppchan_chan_cache_test PROPERTIES LABELS requires-gpu)
