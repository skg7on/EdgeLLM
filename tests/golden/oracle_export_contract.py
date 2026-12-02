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

"""Portable contract for scheduling the pinned MLX-LM reference exporter."""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


class OracleExportTests(unittest.TestCase):
    def test_tokenizer_dependency_must_match_wheel_lock(self):
        from tools.oracle.export_mlx_lm import checked_versions

        with tempfile.TemporaryDirectory() as directory:
            lock = Path(directory) / "requirements.lock"
            lock.write_text("# target wheel\ntokenizers==0.23.3 --hash=sha256:0\n")
            with patch("importlib.metadata.version", return_value="0.23.2"):
                with self.assertRaisesRegex(ValueError, "tokenizers: expected 0.23.3"):
                    checked_versions(lock)

    def test_case_id_cannot_escape_the_payload_directory(self):
        from tools.oracle.export_mlx_lm import validate_cases

        spec = {
            "schema_version": 1, "seed": 1, "context_cap": 16,
            "text_cases": [{"id": "capital", "text": "Paris", "mode": "raw"}],
            "forward_cases": [{"id": "../../../escape", "text_case": "capital",
                               "new_tokens": 1, "split": False}],
        }
        with self.assertRaisesRegex(ValueError, "forward case ID"):
            validate_cases(spec, 16)

    def test_split_prefill_and_decode_keep_committed_kv_behind_history(self):
        from tools.oracle.export_mlx_lm import run_case

        calls = []
        samples = iter([9, 9, 101, 102, 103])

        def forward(ids, start, label, phase, frontier):
            calls.append((list(ids), start, label, phase, frontier))
            return next(samples)

        prompt = [1, 73, 74, 75, 76]
        result = run_case(prompt, [2, 2, 1], 3, 64, [], forward)
        self.assertEqual(
            [([1, 73], 0, "prefill-0", "prefill", False),
             ([74, 75], 2, "prefill-1", "prefill", False),
             ([76], 4, "prefill-2", "prefill", True),
             ([101], 5, "decode-0", "decode", True),
             ([102], 6, "decode-1", "decode", True)],
            calls,
        )
        self.assertEqual(
            [(2, 5, 0), (4, 5, 0), (5, 6, 1), (6, 7, 2), (7, 8, 3)],
            [(step["committed_kv"], step["history_len"], step["emitted"]) for step in result],
        )

    def test_forced_token_and_eos_end_the_schedule(self):
        from tools.oracle.export_mlx_lm import run_case

        calls = []

        def forward(ids, start, *_):
            calls.append((list(ids), start))
            return 99

        result = run_case([1, 2], [2], 3, 16, [3], forward, forced=[8, 3, 9])
        self.assertEqual([([1, 2], 0), ([8], 2)], calls)
        self.assertEqual([99, 99], [step["oracle_top1"] for step in result])
        self.assertEqual([8, 3], [step["emitted_token"] for step in result])
        self.assertEqual("eos", result[-1]["stop_reason"])

    def test_context_rejection_and_zero_outputs_make_no_forward_calls(self):
        from tools.oracle.export_mlx_lm import run_case

        def forbidden(*_):
            self.fail("a context rejection or zero-output case forwarded tokens")

        with self.assertRaisesRegex(ValueError, "context"):
            run_case([1] * 16, [16], 2, 16, [], forbidden)
        self.assertEqual([], run_case([1] * 16, [16], 0, 16, [], forbidden))
        result = run_case([1] * 16, [16], 1, 16, [], lambda *_: 4)
        self.assertEqual(16, result[-1]["committed_kv"])

    def test_malformed_chunks_fail_before_forwarding(self):
        from tools.oracle.export_mlx_lm import run_case

        with self.assertRaisesRegex(ValueError, "chunks"):
            run_case([1, 2, 3], [1, 1], 1, 16, [], lambda *_: self.fail("unexpected forward"))


if __name__ == "__main__":
    unittest.main()
