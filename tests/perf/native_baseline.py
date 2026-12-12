#!/usr/bin/env python3
# Copyright 2026 EdgeLLM contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""T-M1-07.baseline: native vs MLX-LM batch-1 comparison contract.

Exercises ``tools/bench/run_native.py`` with synthetic ratios so the comparison
helper is proven to (a) meet the 0.90 threshold only when both stages reach it,
and (b) reject a mismatched benchmark pair (KV dtype or cache regime) instead of
scoring it.
"""

import argparse
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def reference():
    return {
        "model": "qwen2.5-1.5b-instruct",
        "kv_dtype": "float16",
        "cache": "empty",
        "prompt_tokens": 512,
        "decode_tokens": 128,
        "token_ids": [235, 198, 32],
        "prefill_tokens_per_second": 1000.0,
        "decode_tokens_per_second": 50.0,
    }


class NativeBaselineContract(unittest.TestCase):
    def setUp(self):
        try:
            from tools.bench import run_native
        except ModuleNotFoundError as error:
            self.fail(f"native comparison helper unavailable: {error}")
        self.helper = run_native

    def test_ratio_threshold(self):
        ref = reference()
        below = dict(ref, prefill_tokens_per_second=890.0)  # ratio 0.89
        above = dict(ref, prefill_tokens_per_second=910.0)  # ratio 0.91

        report = self.helper.compare_batch1(below, ref)
        self.assertFalse(report["stages"]["prefill"]["pass"])
        self.assertAlmostEqual(report["stages"]["prefill"]["ratio"], 0.89)
        self.assertTrue(report["stages"]["decode"]["pass"])
        self.assertFalse(report["pass"])

        report = self.helper.compare_batch1(above, ref)
        self.assertTrue(report["stages"]["prefill"]["pass"])
        self.assertAlmostEqual(report["stages"]["prefill"]["ratio"], 0.91)
        self.assertTrue(report["pass"])

    def test_shortfall_preserved_with_stage(self):
        ref = reference()
        native = dict(ref, decode_tokens_per_second=40.0)  # ratio 0.80
        report = self.helper.compare_batch1(native, ref)
        self.assertTrue(report["stages"]["prefill"]["pass"])
        self.assertFalse(report["stages"]["decode"]["pass"])
        self.assertEqual(report["stages"]["decode"]["native_tokens_per_second"], 40.0)
        self.assertEqual(report["stages"]["decode"]["reference_tokens_per_second"], 50.0)
        self.assertAlmostEqual(report["stages"]["decode"]["ratio"], 0.80)

    def test_mismatched_pair_rejected(self):
        ref = reference()
        for field, value in (
            ("kv_dtype", "bfloat16"),
            ("cache", "seeded_prefix"),
            ("model", "qwen3-4b"),
            ("prompt_tokens", 256),
            ("decode_tokens", 64),
        ):
            with self.subTest(field=field):
                other = dict(ref, **{field: value})
                with self.assertRaisesRegex(ValueError, field):
                    self.helper.compare_batch1(ref, other)

    def test_divergent_ids_rejected(self):
        ref = reference()
        other = dict(ref, token_ids=[235, 198, 999])
        with self.assertRaisesRegex(ValueError, "token_ids"):
            self.helper.compare_batch1(ref, other)
        # A different length is also a divergence, not a silent comparison.
        shorter = dict(ref, token_ids=[235])
        with self.assertRaisesRegex(ValueError, "token_ids"):
            self.helper.compare_batch1(ref, shorter)

    def test_invalid_sample_rejected(self):
        ref = reference()
        for field, value in (
            ("kv_dtype", "int8"),
            ("cache", "warm"),
            ("prompt_tokens", 0),
            ("decode_tokens", -1),
            ("token_ids", []),
            ("token_ids", [235, -1]),
            ("prefill_tokens_per_second", 0),
            ("decode_tokens_per_second", -1),
        ):
            with self.subTest(field=field):
                bad = dict(ref, **{field: value})
                with self.assertRaises(ValueError):
                    self.helper.compare_batch1(bad, ref)
        for missing in ("model", "kv_dtype", "cache", "prompt_tokens",
                        "decode_tokens", "token_ids"):
            with self.subTest(missing=missing):
                bad = dict(ref)
                del bad[missing]
                with self.assertRaisesRegex(ValueError, missing):
                    self.helper.compare_batch1(bad, ref)

    def test_unknown_stage_rejected(self):
        ref = reference()
        with self.assertRaisesRegex(ValueError, "stage"):
            self.helper.stage_ratio(ref, ref, "prefill_and_decode")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--repo-root", type=Path, default=ROOT)
    args, rest = parser.parse_known_args()
    if args.repo_root.resolve() != ROOT:
        parser.error("--repo-root must identify the checkout containing this test")
    unittest.main(argv=[sys.argv[0], *rest], verbosity=2)
