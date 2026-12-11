# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

add_subdirectory(cellAssociate)
add_subdirectory(channInput)
add_subdirectory(cusolverSvd)
add_subdirectory(eigenMatOp)
add_subdirectory(ml)
add_subdirectory(multiCellSchedulerUeSelection)
add_subdirectory(multiCellMuMimoScheduler)
add_subdirectory(singleCellScheduler)
add_subdirectory(cpuMatAlg)
add_subdirectory(tvLoadingTest)
add_subdirectory(multiCellSrsScheduler)
add_subdirectory(scheduleTrafficTest)
add_subdirectory(trafficModel)
add_subdirectory(muMimoUeGrpL2Integration)
add_subdirectory(pfmSort)

# Optional internal-only examples (not part of the public release).
if (EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/internal/CMakeLists.txt)
    add_subdirectory(internal)
endif()
