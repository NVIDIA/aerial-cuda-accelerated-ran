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

"""Test the production ownership policy and selected module ABI without CUDA."""

import gc
import importlib.util
import sys
import sysconfig
import unittest
import weakref
from pathlib import Path

MODULE_NAME = "_pyaerial_result_lifetime_test"
MODULE_PATH = Path(sys.argv.pop(1))
EXPECTED_ABI = sys.argv.pop(1)
spec = importlib.util.spec_from_file_location(MODULE_NAME, MODULE_PATH)
if spec is None or spec.loader is None:
    raise ImportError(f"Cannot load test extension: {MODULE_PATH}")
bindings = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bindings)


class ResultLifetimeTests(unittest.TestCase):
    """Retaining one result element must retain and eventually release its owner."""

    def test_module_matches_selected_abi(self):
        """The test extension must use the ABI requested by its parent build."""
        if EXPECTED_ABI == "abi3":
            suffix = ".pyd" if sys.platform == "win32" else ".abi3.so"
        else:
            self.assertEqual(EXPECTED_ABI, "cpython")
            suffix = sysconfig.get_config_var("EXT_SUFFIX")
        self.assertEqual(Path(bindings.__file__).name,
                         "_pyaerial_result_lifetime_test" + suffix)

    def test_elements_keep_their_owner_alive(self):
        """Flat and nested outputs preserve the owner after container deletion."""
        for shape in ("list", "tuple", "nested"):
            with self.subTest(shape=shape):
                owner = bindings.Owner(37)
                reference = weakref.ref(owner)
                result = getattr(owner, shape)()
                element = result["elements"][0] if shape == "nested" else result[0]
                del result, owner
                gc.collect()
                self.assertIsNotNone(reference())
                self.assertEqual(element.read(), 37)
                del element
                gc.collect()
                self.assertIsNone(reference())


if __name__ == "__main__":
    unittest.main()
