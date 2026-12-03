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

"""Portable M0.04 benchmark contract."""

import argparse
from copy import deepcopy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
DIGEST = "sha256:" + "0" * 64
SLO = {"ttft_ns": 400_000_000, "p95_itl_ns": 200_000_000}
REQUESTS = [
    {"id": request_id, "scheduled_ns": offset, "max_tokens": 3,
     "prompt_sha256": DIGEST, "cache": {"kind": "empty", "offset": 0}}
    for request_id, offset in zip("ABCD", (0, 500_000_000, 1_200_000_000, 2_500_000_000))
]


class BenchmarkContract(unittest.TestCase):
    def setUp(self):
        try:
            from tools.bench import contract
        except ModuleNotFoundError as error:
            self.fail(f"benchmark contract unavailable: {error}")
        self.contract = contract
        self.workload = {"requests": deepcopy(REQUESTS)}
        self.events = contract.load_jsonl(
            ROOT / "tests/perf/fixtures/m0-04-four-seconds.jsonl"
        )

    def test_four_second_replay(self):
        self.contract.validate_replay(self.events, self.workload)
        result = self.contract.summarize_replay(self.events, self.workload, SLO)
        expected = dict(arrivals=4, completed=3, rejected=1, cancelled=0,
                        qualifying=2, slo_misses=1, wall_ns=4_000_000_000, goodput_rps=0.5)
        self.assertEqual({key: result[key] for key in expected}, expected)
        self.assertEqual(result["requests"]["B"]["ttft_ns"], SLO["ttft_ns"])
        self.assertTrue(result["requests"]["B"]["qualifies"])
        self.assertFalse(result["requests"]["C"]["qualifies"])

    def test_final_drain_counts_after_last_emit(self):
        self.events[-1]["t_ns"] = 5_000_000_000
        result = self.contract.summarize_replay(self.events, self.workload, SLO)
        self.assertEqual(result["goodput_rps"], 0.4)

    def test_nearest_rank(self):
        self.assertEqual(self.contract.nearest_rank(range(1, 21), 95), 19)
        self.assertIsNone(self.contract.nearest_rank([], 95))

    def test_trace_lifecycle_and_clock(self):
        for index, field, value, message in [
            (2, "t_ns", -1, "time"),
            (4, "seq", 5, "sequence"),
            (7, "id", "A", "arrival"),
            (4, "ordinal", 3, "ordinal"),
            (-1, "dropped", 1, "dropped"),
            (-1, "t_ns", 3_000_000_000, "time"),
        ]:
            with self.subTest(index=index, field=field):
                events = deepcopy(self.events)
                events[index][field] = value
                with self.assertRaisesRegex(ValueError, message):
                    self.contract.validate_replay(events, self.workload)

    def test_early_eos_and_cancel_never_qualify(self):
        for disposition, reason in [("short", "eos"), ("cancelled", "cancelled")]:
            with self.subTest(disposition=disposition):
                events = [
                    event for event in deepcopy(self.events)
                    if not (event.get("id") == "B" and event.get("ordinal", 0) > 1)
                ]
                for seq, event in enumerate(events):
                    event["seq"] = seq
                    if event.get("id") == "B" and event["event"] == "terminal":
                        event.update(disposition=disposition, reason=reason, emitted=1)
                result = self.contract.summarize_replay(events, self.workload, SLO)
                self.assertEqual(result["arrivals"], 4)
                self.assertEqual(result["qualifying"], 1)
                self.assertEqual(result[disposition], 1)
                self.assertIsNone(result["requests"]["B"]["tpot_ns"])
                self.assertIsNone(result["requests"]["B"]["p95_itl_ns"])

    def test_comparison_rejects_identity_mutations(self):
        ref = dict(workload=dict(input_sha256=DIGEST, max_tokens=3, eos_policy="fixed",
                                 sampler=dict(seed=1), kv_dtype="float16", cache="empty",
                                 trace_sha256=DIGEST, cap_bytes=None),
                   slo_sha256=DIGEST, device=dict(name="test", power="AC"), boundary="api")
        for path, value in [
            (("workload", "input_sha256"), "changed"),
            (("workload", "max_tokens"), 4),
            (("workload", "cache"), "warm"),
            (("workload", "eos_policy"), "stop"),
            (("workload", "sampler", "seed"), 2),
            (("workload", "kv_dtype"), "bfloat16"),
            (("workload", "trace_sha256"), "changed"),
            (("workload", "cap_bytes"), 1),
            (("slo_sha256",), "changed"),
            (("device", "power"), "battery"),
        ]:
            with self.subTest(path=path):
                candidate = deepcopy(ref)
                target = candidate
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] = value
                with self.assertRaisesRegex(ValueError, path[-1]):
                    self.contract.assert_matched(ref, candidate)
        self.assertEqual(self.contract.digest(ref), self.contract.digest(dict(reversed(list(ref.items())))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--repo-root", type=Path, default=ROOT)
    args, rest = parser.parse_known_args()
    if args.repo_root.resolve() != ROOT:
        parser.error("--repo-root must identify the checkout containing this test")
    unittest.main(argv=[sys.argv[0], *rest], verbosity=2)
