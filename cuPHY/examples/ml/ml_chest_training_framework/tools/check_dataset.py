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

"""Self-test of an data version (dataset/offline_dataset.py, configs/data.py).

Checks, on the first test entry of the data version:

* reproducibility: the same entry gives the same rows (fingerprint), any DataLoader worker
  layout gives identical rows, ``resample=False`` keeps the data fixed across epochs,
  ``resample=True`` draws new noise every epoch, another seed gives other data;
* noise level: residual power / LS signal power x SNR = 0 dB (the SNR refers to the row's LS
  signal power);
* the recipe and fingerprint of every train / val / test entry are printed.

    python tools/check_dataset.py --data_version example [--data_root data]
"""
import argparse
import os
import sys
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.data import get_data_registration          # noqa: E402
from dataset.offline_dataset import OfflineDmrsDataset    # noqa: E402


def _ok(cond: Any, msg: str) -> bool:
    """Print PASS / FAIL for one check and return the result."""
    print(("  PASS " if cond else "  FAIL ") + msg)
    return bool(cond)


def main() -> None:
    """Run the self-test on one data version."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_version", default="example")
    ap.add_argument("--data_root", default=None)
    ap.add_argument("--data_registry", default=None, help="JSON file of additional data versions")
    a = ap.parse_args()
    reg = get_data_registration(a.data_version, a.data_root, a.data_registry)

    print("entries")
    for split in ("train", "val", "test"):
        for e in (reg[split] if isinstance(reg[split], list) else [reg[split]]):
            ds = OfflineDmrsDataset(**e)
            r = ds.recipe()
            print(f"  {split:5s} {r['mode']:4s} seed {r['seed']:<5d} samples {r['sample_range']} rows {r['n_rows']:<8d}"
                  f" fingerprint {ds.fingerprint(8)[:12]}")

    print("checks")
    spec = (reg["test"] if isinstance(reg["test"], list) else [reg["test"]])[0]
    ok = True
    d1, d2 = OfflineDmrsDataset(**spec), OfflineDmrsDataset(**spec)
    ok &= _ok(d1.fingerprint() == d2.fingerprint(), "same entry -> same data")
    col = OfflineDmrsDataset.collate_fn
    same = True
    for b0, b3 in zip(DataLoader(d1, 8, num_workers=0, collate_fn=col), DataLoader(d1, 8, num_workers=3, collate_fn=col),
                      strict=True):
        if not torch.equal(b0["clean_input"], b3["clean_input"]):
            same = False
            break
    ok &= _ok(same, "0 vs 3 DataLoader workers: identical rows")
    fixed = OfflineDmrsDataset(**dict(spec, resample=False))
    g = fixed.fingerprint()
    fixed.on_epoch_end()
    ok &= _ok(g == fixed.fingerprint(), "resample=False: same data every epoch")
    tr = OfflineDmrsDataset(**dict(spec, resample=True))
    g = tr.fingerprint()
    tr.on_epoch_end()
    ok &= _ok(g != tr.fingerprint(), "resample=True: new noise every epoch")
    ok &= _ok(OfflineDmrsDataset(**dict(spec, seed=spec["seed"] + 1)).fingerprint() != d2.fingerprint(),
              "different seed -> different data")
    noisy, clean = OfflineDmrsDataset(**spec), OfflineDmrsDataset(**dict(spec, noise=False))
    d = []
    for k in range(len(noisy)):
        rn, rc = noisy.row(k), clean.row(k)
        par = int(rc["pilot_sc_parity"])
        p_sig = np.mean(np.abs(noisy.ls_gain * rc["H_gt"][0, :, par::2].numpy()) ** 2)
        p_res = np.mean(np.abs((rn["clean_input"] - rc["clean_input"]).numpy()) ** 2)
        d.append(10 * np.log10(p_res / p_sig) + float(rn["snr"]))
    ok &= _ok(abs(np.median(d)) < 0.3, f"noise level: residual / LS signal power x SNR {np.median(d):+.3f} dB")
    print("ALL PASS" if ok else "SOME FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
