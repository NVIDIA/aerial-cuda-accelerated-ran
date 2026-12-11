<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# Shared code for the ML training frameworks

Python code that more than one framework under `cuPHY/examples/ml/` uses.
Like the frameworks, it is outside the CMake build.

## `weight_pack.py`

Reads and writes the weight pack that the cuPHY ML runtimes link into their
shared libraries and parse with a `WeightPack` class
(`cuPHY/src/cuphy/ml_*/model/ml_*_weights.h`). All of them use the same
container, told apart by an 8-byte magic:

| Runtime | Magic | Exporter |
|---|---|---|
| ML beamforming weights (`ml_bfw`) | `MLBFWPK1` | `ml_bf_training_framework/training/export_weights.py` |
| ML channel estimation (`ml_chest`) | `MLCHWPK1` | not yet in this tree |

```
[0  ..8 )  magic
[8  ..12)  uint32 version (1)
[12 ..16)  uint32 entry count
[16 ..24)  uint64 data offset
[24 ..off) manifest: { uint32 name length, name bytes (UTF-8),
                       uint64 payload offset in bytes, uint64 FP16 count }
[off..end) FP16 payload
```

All integers are little-endian. The manifest ends exactly at the data offset,
the data offset and every payload offset are 2-byte aligned, and names are
unique.

The module knows nothing about any model and needs only NumPy. A model's
export script turns its checkpoint into an ordered `{kernel tensor name:
array}` dict, which is the model-specific part, and calls:

```python
import weight_pack

blob = weight_pack.pack(weight_pack.MAGIC_ML_BFW, tensors)    # cast to FP16, in dict order
back = weight_pack.unpack(blob, weight_pack.MAGIC_ML_BFW)     # {name: FP16 array}, validated
rows = weight_pack.compare(tensors, back)                     # [(name, max |diff| or None)]
```

Frameworks are plain script directories, not installed packages, so an
exporter imports the module by putting this directory on `sys.path`.

## Tests

```bash
cd cuPHY/examples/ml/common
python3 -m unittest discover -s tests -v
```

The tests need only NumPy and finish in under a second.
