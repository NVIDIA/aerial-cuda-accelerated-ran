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

"""Private display support for mixed-channel catalog diagnostics."""

from __future__ import annotations

import numpy as np

from aerial_lls.runtime.host_snapshot import tensor_to_numpy_snapshot


def _plot_mixed_time_frequency_grid(grid, *, title: str) -> None:
    """Display first-antenna magnitude at the terminal diagnostic boundary."""
    values = tensor_to_numpy_snapshot(grid)
    if values.ndim != 3 or any(size == 0 for size in values.shape):
        raise ValueError(
            "time-frequency grid must have nonempty subcarrier, symbol and antenna axes"
        )

    import matplotlib.pyplot as plt

    figure, axis = plt.subplots()
    image = axis.pcolormesh(np.abs(values[:, :, 0]), shading="nearest")
    axis.set_xlabel("OFDM symbol")
    axis.set_ylabel("Subcarrier")
    axis.set_title(title)
    figure.colorbar(image, ax=axis, label="Magnitude")
    figure.canvas.draw_idle()
    plt.show(block=False)
