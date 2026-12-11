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

"""Complete translation of ``nr_matlab/genCfgTemplate.m``."""

from __future__ import annotations

from pathlib import Path

from aerial_lls.interop.matlab.payload import reset_matlab_global_rng
from aerial_lls.interop.matlab.yaml_io import WriteYaml
from aerial_lls.sim.configuration.initSysPar import initSysPar
from aerial_lls.sim.configuration.syspar_yaml_view import syspar_yaml_view

YAML_LICENSE_HEADER = """# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""


def genCfgTemplate(
    fileName: str | Path = "cfg_template.yaml", dlul: str = "DL"
) -> None:
    # Template payloads must not depend on the process's preceding RNG use.
    # Match MATLAB's explicit ``rng(0, 'threefry')`` reset.
    SysPar = initSysPar(rng_stream=reset_matlab_global_rng(0, generator="threefry"))
    downlink = dlul == "DL"
    SysPar.testAlloc.dl = int(downlink)
    SysPar.testAlloc.ul = int(not downlink)
    for channel in ("ssb", "pdcch", "pdsch", "csirs"):
        SysPar.testAlloc[channel] = int(downlink)
    for channel in ("prach", "pucch", "pusch", "srs"):
        SysPar.testAlloc[channel] = int(not downlink)

    destination = Path(fileName)
    temporary = destination.with_name("temp_cfg_template.yaml")
    try:
        WriteYaml(temporary, syspar_yaml_view(SysPar))
        destination.write_text(
            f"{YAML_LICENSE_HEADER}\n{temporary.read_text(encoding='utf-8')}",
            encoding="utf-8",
        )
    finally:
        temporary.unlink(missing_ok=True)


__all__ = ["YAML_LICENSE_HEADER", "genCfgTemplate"]
