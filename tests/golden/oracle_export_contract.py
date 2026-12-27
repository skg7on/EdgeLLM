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

import hashlib
import json
from pathlib import Path
import struct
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


class FakeDetokenizer:
    """Locked-detokenizer interface stand-in for portable exporter contracts."""

    def __init__(self, pieces, final=""):
        self._pieces = dict(pieces)
        self._final = final
        self._last = ""
        self.added = []
        self.finalized = False

    def add_token(self, token_id):
        if token_id not in self._pieces:
            raise ValueError(f"missing token ID {token_id}")
        self.added.append(token_id)
        self._last = self._pieces[token_id]

    def piece_bytes(self, token_id):
        if token_id not in self._pieces:
            raise ValueError(f"missing token ID {token_id}")
        return self._pieces[token_id].encode("utf-8")

    @property
    def last_segment(self):
        return self._last

    def finalize(self):
        self.finalized = True
        self._last = self._final


class LockedByteDetokenizer:
    """Test fake reproducing locked streaming deferral over raw BPE pieces."""

    def __init__(self, pieces):
        self._pieces = dict(pieces)
        self._pending = b""
        self._text = ""
        self._last = ""
        self.added = []
        self.finalized = False

    def add_token(self, token_id):
        if token_id not in self._pieces:
            raise ValueError(f"missing token ID {token_id}")
        self.added.append(token_id)
        raw = self._pieces[token_id]
        self._pending += raw
        converted = self._pending.replace(b"\x00", b"\xc4\x80")
        text = converted.decode("utf-8", "replace")
        if not text.endswith("\ufffd") and raw != b" ":
            self._pending = b""
            self._last = self._maybe_trim(text)
        else:
            self._last = ""

    def piece_bytes(self, token_id):
        if token_id not in self._pieces:
            raise ValueError(f"missing token ID {token_id}")
        return self._pieces[token_id]

    @property
    def last_segment(self):
        return self._last

    def finalize(self):
        self.finalized = True
        text = self._pending.decode("utf-8", "replace")
        self._pending = b""
        self._last = self._maybe_trim(text)

    def _maybe_trim(self, text):
        if text.startswith(" ") and not self._text:
            text = text[1:]
        self._text += text
        return text


class QwenCliExporterTests(unittest.TestCase):
    def _pieces(self):
        return {
            50: "hello ",
            51: "ST",
            52: "OP world",
            53: " A",
            54: "B",
            99: "<|im_end|>",
        }

    def _detokenizer(self, pieces=None, final=""):
        source = self._pieces() if pieces is None else pieces
        made = []

        def create():
            instance = FakeDetokenizer(source, final=final)
            made.append(instance)
            return instance

        return create, made

    def _forward(self, sequence, calls):
        iterator = iter(sequence)

        def forward(ids, start, label, phase, frontier):
            calls.append((list(ids), start, label, phase, frontier))
            return next(iterator)

        return forward

    def _byte_detokenizer(self, pieces):
        made = []

        def create():
            instance = LockedByteDetokenizer(pieces)
            made.append(instance)
            return instance

        return create, made

    def _receipt(self, result, **overrides):
        from tools.oracle.export_qwen_cli import make_cli_receipt

        arguments = {
            "profile": "qwen2.5-1.5b-instruct-4bit",
            "model_revision": "8b403126fc14f14cfc99bb4cfa72ecbc129ea677",
            "identities": {
                "lock_sha256": "a" * 64,
                "exporter_sha256": "b" * 64,
            },
            "template_arguments": {"add_generation_prompt": True},
            "rendered_utf8_hex": "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n".encode().hex(),
            "max_new_tokens": 4,
            "eos_token_ids": [99],
            "stop_strings": [],
        }
        arguments.update(overrides)
        return make_cli_receipt(result, **arguments)

    def test_zero_tokens_makes_no_forward_calls(self):
        from tools.oracle.export_qwen_cli import render_cli_output

        def forbidden(*_):
            self.fail("a zero-output request forwarded tokens")

        create, made = self._detokenizer()
        result = render_cli_output([1, 2], 0, 16, [99], forbidden, create)
        self.assertEqual([], result["generated_ids"])
        self.assertEqual([1, 2], result["history"])
        self.assertEqual(b"", result["output_bytes"])
        self.assertEqual(0, result["output_count"])
        self.assertEqual(0, result["output_byte_count"])
        self.assertEqual("max_tokens", result["finish_reason"])
        self.assertEqual(0, result["forward_calls"])
        self.assertEqual(1, len(made))
        self.assertEqual([], made[0].added)
        receipt = self._receipt(result, max_new_tokens=0)
        self.assertEqual("max_tokens", receipt["finish_reason"])
        self.assertEqual([], receipt["generated_ids"])
        self.assertIsNone(receipt["terminal_token_id"])

    def test_eos_first_retains_id_once_and_hides_bytes(self):
        from tools.oracle.export_qwen_cli import render_cli_output

        calls = []
        create, made = self._detokenizer()
        result = render_cli_output(
            [1, 2], 4, 16, [99], self._forward([99, 50], calls), create)
        self.assertEqual(1, len(calls))
        self.assertEqual([99], result["generated_ids"])
        self.assertEqual([1, 2, 99], result["history"])
        self.assertEqual(b"", result["output_bytes"])
        self.assertEqual("eos", result["finish_reason"])
        self.assertEqual(1, result["output_count"])
        self.assertEqual(0, result["output_byte_count"])
        self.assertEqual(1, result["forward_calls"])
        self.assertNotIn(99, made[0].added)
        receipt = self._receipt(result)
        self.assertEqual("eos", receipt["finish_reason"])
        self.assertEqual(99, receipt["terminal_token_id"])
        self.assertEqual([99], receipt["generated_ids"])
        self.assertEqual(1, receipt["output_count"])

    def test_two_token_cap_stops_without_extra_decode(self):
        from tools.oracle.export_qwen_cli import render_cli_output

        calls = []
        create, made = self._detokenizer()
        result = render_cli_output(
            [1, 2], 2, 16, [99], self._forward([50, 53, 54], calls), create)
        self.assertEqual(2, len(calls))
        self.assertEqual([50, 53], result["generated_ids"])
        self.assertEqual([1, 2, 50, 53], result["history"])
        self.assertEqual(b"hello  A", result["output_bytes"])
        self.assertEqual("max_tokens", result["finish_reason"])
        self.assertEqual("length", result["reference_stop_reason"])
        self.assertEqual(2, result["output_count"])
        self.assertEqual(8, result["output_byte_count"])
        self.assertEqual(2, result["forward_calls"])
        self.assertEqual([50, 53], made[0].added)
        self.assertTrue(made[0].finalized)
        receipt = self._receipt(result, max_new_tokens=2)
        self.assertEqual("max_tokens", receipt["finish_reason"])

    def test_token_completing_stop_is_retained_and_stop_hidden(self):
        from tools.oracle.export_qwen_cli import render_cli_output

        calls = []
        create, made = self._detokenizer()
        result = render_cli_output(
            [1, 2], 4, 16, [99], self._forward([50, 51, 52], calls), create,
            stop_strings=["STOP"])
        self.assertEqual(3, len(calls))
        self.assertEqual([50, 51, 52], result["generated_ids"])
        self.assertEqual([1, 2, 50, 51, 52], result["history"])
        self.assertEqual(b"hello ", result["output_bytes"])
        self.assertEqual("stop", result["finish_reason"])
        self.assertEqual(3, result["output_count"])
        self.assertEqual(6, result["output_byte_count"])
        self.assertEqual(3, result["forward_calls"])
        self.assertFalse(made[0].finalized)

        calls = []
        create, _ = self._detokenizer()
        result = render_cli_output(
            [1, 2], 4, 16, [99], self._forward([51, 52], calls), create,
            stop_strings=["ST"])
        self.assertEqual(1, len(calls))
        self.assertEqual([51], result["generated_ids"])
        self.assertEqual(b"", result["output_bytes"])
        self.assertEqual("stop", result["finish_reason"])

        calls = []
        create, _ = self._detokenizer({52: "abSTOPcd"})
        result = render_cli_output(
            [1, 2], 4, 16, [99], self._forward([52], calls), create,
            stop_strings=["STOP"])
        self.assertEqual(1, len(calls))
        self.assertEqual([52], result["generated_ids"])
        self.assertEqual(b"ab", result["output_bytes"])
        self.assertEqual("stop", result["finish_reason"])

    def test_finalize_replacement_and_locked_piece_flow(self):
        from tools.oracle.export_qwen_cli import render_cli_output

        calls = []
        create, made = self._detokenizer({50: ""}, final="\ufffd")
        result = render_cli_output(
            [1, 2], 1, 16, [99], self._forward([50], calls), create)
        self.assertEqual([50], result["generated_ids"])
        self.assertEqual("\ufffd".encode(), result["output_bytes"])
        self.assertEqual("max_tokens", result["finish_reason"])
        self.assertTrue(made[0].finalized)

        calls = []
        create, _ = self._detokenizer({50: ""}, final="🙂")
        result = render_cli_output(
            [1, 2], 1, 16, [99], self._forward([50], calls), create)
        self.assertEqual("🙂".encode(), result["output_bytes"])

    def test_deferred_space_stop_ends_on_stop_token_without_extra_forward(self):
        from tools.oracle.export_qwen_cli import render_cli_output

        for max_new_tokens in (8, 2):
            calls = []
            create, made = self._byte_detokenizer(
                {50: b"A", 51: b" ", 52: b"EXTRA"})
            result = render_cli_output(
                [1, 2], max_new_tokens, 16, [99],
                self._forward([50, 51, 52], calls), create,
                stop_strings=[" "])
            self.assertEqual(2, len(calls))
            self.assertEqual([50, 51], result["generated_ids"])
            self.assertEqual(2, result["forward_calls"])
            self.assertEqual(b"A", result["output_bytes"])
            self.assertEqual("41", result["decoded_utf8_hex"])
            self.assertEqual("stop", result["finish_reason"])
            self.assertEqual("stop", result["reference_stop_reason"])
            self.assertEqual(2, result["output_count"])
            self.assertEqual([50, 51], made[0].added)
            self.assertTrue(made[0].finalized)

    def test_multi_token_stop_ending_in_whitespace_stops_early(self):
        from tools.oracle.export_qwen_cli import render_cli_output

        calls = []
        create, made = self._byte_detokenizer(
            {50: b"hello", 51: b".", 52: b" ", 53: b"tail"})
        result = render_cli_output(
            [1, 2], 8, 16, [99], self._forward([50, 51, 52, 53], calls),
            create, stop_strings=[". "])
        self.assertEqual(3, len(calls))
        self.assertEqual([50, 51, 52], result["generated_ids"])
        self.assertEqual(b"hello", result["output_bytes"])
        self.assertEqual("stop", result["finish_reason"])
        self.assertEqual([50, 51, 52], made[0].added)

    def test_finalization_stop_replaces_max_tokens_reason(self):
        from tools.oracle.export_qwen_cli import render_cli_output

        calls = []
        create, made = self._byte_detokenizer({50: b"\xf0\x9f"})
        result = render_cli_output(
            [1, 2], 1, 16, [99], self._forward([50], calls), create,
            stop_strings=["\ufffd"])
        self.assertEqual(1, len(calls))
        self.assertEqual([50], result["generated_ids"])
        self.assertEqual(1, result["forward_calls"])
        self.assertEqual(b"", result["output_bytes"])
        self.assertEqual("stop", result["finish_reason"])
        self.assertEqual("length", result["reference_stop_reason"])
        self.assertTrue(made[0].finalized)

    def test_byte_zero_token_renders_like_locked_detokenizer(self):
        from tools.oracle.export_qwen_cli import render_cli_output

        calls = []
        create, _ = self._byte_detokenizer({50: b"\x00"})
        result = render_cli_output(
            [1, 2], 1, 16, [99], self._forward([50], calls), create)
        self.assertEqual([50], result["generated_ids"])
        self.assertEqual(b"\xc4\x80", result["output_bytes"])
        self.assertEqual("c480", result["decoded_utf8_hex"])
        self.assertEqual("max_tokens", result["finish_reason"])

    def test_long_space_run_is_trimmed_and_bounded(self):
        from tools.oracle.export_qwen_cli import EagerStream, render_cli_output

        eager = EagerStream()
        pieces = [eager.add_piece(b" ") for _ in range(2048)]
        self.assertEqual(2047, sum(len(piece) for piece in pieces))
        self.assertEqual(b"", eager.finalize())
        self.assertEqual(b"", EagerStream().finalize())
        zero = EagerStream()
        self.assertEqual(b"\xc4\x80", zero.add_piece(b"\x00"))
        self.assertEqual(b"", zero.finalize())
        calls = []
        create, _ = self._byte_detokenizer({50: b" "})
        result = render_cli_output(
            [1, 2], 2048, 4096, [99],
            lambda *_args: 50, create)
        self.assertEqual(2048, result["output_count"])
        self.assertEqual(2048, result["forward_calls"])
        self.assertEqual(b" " * 2047, result["output_bytes"])

    def test_missing_token_id_is_rejected(self):
        from tools.oracle.export_qwen_cli import render_cli_output

        calls = []
        create, _ = self._detokenizer({50: "ok"})
        with self.assertRaisesRegex(ValueError, "missing token ID 77"):
            render_cli_output(
                [1, 2], 2, 16, [99], self._forward([77], calls), create)
        self.assertEqual(1, len(calls))

    def test_stop_matcher_reference_cases(self):
        from tools.oracle.export_qwen_cli import StopMatcher

        decoder = StopMatcher(["###"])
        self.assertEqual(b"ok", decoder.feed(b"ok#"))
        self.assertEqual(b"", decoder.feed(b"#"))
        self.assertEqual(b"", decoder.feed(b"#"))
        self.assertTrue(decoder.matched_stop)
        self.assertEqual(b"", decoder.feed(b"tail"))
        self.assertEqual(b"", decoder.finish())

        decoder = StopMatcher(["###"])
        self.assertEqual(b"ok", decoder.feed(b"ok##"))
        self.assertEqual(b"##", decoder.finish())

        decoder = StopMatcher(["ab", "bc"])
        self.assertEqual(b"", decoder.feed(b"a"))
        self.assertEqual(b"", decoder.feed(b"b"))
        self.assertTrue(decoder.matched_stop)

        decoder = StopMatcher()
        self.assertEqual("🙂".encode(), decoder.feed("🙂".encode()))
        self.assertEqual(b"", decoder.finish())

        with self.assertRaisesRegex(ValueError, "stop"):
            StopMatcher([""])

    def test_finish_reason_normalization_is_explicit(self):
        from tools.oracle.export_qwen_cli import normalize_finish_reason

        self.assertEqual("max_tokens", normalize_finish_reason("length"))
        self.assertEqual("max_tokens", normalize_finish_reason(None))
        self.assertEqual("eos", normalize_finish_reason("eos"))
        self.assertEqual("stop", normalize_finish_reason("stop"))
        with self.assertRaises(ValueError):
            normalize_finish_reason("cancelled")

    def test_receipt_hashes_and_rejections(self):
        from tools.oracle.export_qwen_cli import render_cli_output, validate_cli_receipt

        calls = []
        create, _ = self._detokenizer()
        result = render_cli_output(
            [1, 2], 2, 16, [99], self._forward([50, 53], calls), create)
        receipt = self._receipt(result, max_new_tokens=2)
        self.assertEqual(
            hashlib.sha256(struct.pack("<II", 1, 2)).hexdigest(),
            receipt["field_hashes"]["input_ids_sha256"])
        self.assertEqual(
            hashlib.sha256(struct.pack("<II", 50, 53)).hexdigest(),
            receipt["field_hashes"]["generated_ids_sha256"])
        self.assertEqual(
            hashlib.sha256(b"hello  A").hexdigest(),
            receipt["field_hashes"]["decoded_utf8_sha256"])
        validate_cli_receipt(receipt)

        altered = json.loads(json.dumps(receipt))
        altered["decoded_utf8_hex"] = altered["decoded_utf8_hex"][:-2] + "58"
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            validate_cli_receipt(altered)

        partial = json.loads(json.dumps(receipt))
        del partial["field_hashes"]
        with self.assertRaisesRegex(ValueError, "partial receipt"):
            validate_cli_receipt(partial)

        stale = json.loads(json.dumps(receipt))
        with self.assertRaisesRegex(ValueError, "stale receipt"):
            validate_cli_receipt(stale, lock_sha256="c" * 64)
        with self.assertRaisesRegex(ValueError, "stale receipt"):
            validate_cli_receipt(stale, exporter_sha256="d" * 64)
        with self.assertRaisesRegex(ValueError, "stale receipt"):
            validate_cli_receipt(stale, model_revision="0" * 40)

        extra = json.loads(json.dumps(receipt))
        extra["forward_calls"] += 1
        with self.assertRaisesRegex(ValueError, "decode step"):
            validate_cli_receipt(extra)

        with self.assertRaisesRegex(ValueError, "prompt-ids"):
            validate_cli_receipt(receipt, prompt_ids_json="[1,2,3]\n")

    def test_stale_directory_partial_and_deterministic_repeat(self):
        from tools.oracle.export_qwen_cli import (
            collect_identities,
            render_cli_output,
            verify_cli_receipt_dir,
            write_cli_receipt,
        )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            lock = root / "lock.json"
            exporter = root / "exporter.py"
            lock.write_text('{"revision": {"resolved_commit": "abc"}}\n')
            exporter.write_text("# tool\n")
            identities = {
                "lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest(),
                "exporter_sha256": hashlib.sha256(exporter.read_bytes()).hexdigest(),
            }
            first = root / "first"
            second = root / "second"
            receipts = []
            for out in (first, second):
                calls = []
                create, _ = self._detokenizer()
                result = render_cli_output(
                    [1, 2], 2, 16, [99], self._forward([50, 53], calls), create)
                receipt = self._receipt(
                    result, model_revision="abc", identities=identities,
                    max_new_tokens=2)
                write_cli_receipt(out, receipt, result["input_ids"],
                                  lock_path=lock, exporter_path=exporter)
                receipts.append((out / "cli.json").read_bytes())
            self.assertEqual(receipts[0], receipts[1])
            self.assertEqual((first / "prompt-ids.json").read_bytes(),
                             (second / "prompt-ids.json").read_bytes())
            self.assertEqual((first / "prompt-ids.json").read_text(), "[1,2]\n")
            verify_cli_receipt_dir(first, lock_path=lock, exporter_path=exporter)

            lock.write_text('{"revision": {"resolved_commit": "changed"}}\n')
            with self.assertRaisesRegex(ValueError, "stale receipt"):
                verify_cli_receipt_dir(first, lock_path=lock, exporter_path=exporter)
            lock.write_text('{"revision": {"resolved_commit": "abc"}}\n')
            exporter.write_text("# changed tool\n")
            with self.assertRaisesRegex(ValueError, "stale receipt"):
                verify_cli_receipt_dir(first, lock_path=lock, exporter_path=exporter)
            exporter.write_text("# tool\n")

            (first / "prompt-ids.json").unlink()
            with self.assertRaisesRegex(ValueError, "partial receipt"):
                verify_cli_receipt_dir(first, lock_path=lock, exporter_path=exporter)
            (first / "prompt-ids.json").write_text("[1,2]\n")
            (first / "cli.json").write_text("{")
            with self.assertRaisesRegex(ValueError, "partial or corrupt"):
                verify_cli_receipt_dir(first, lock_path=lock, exporter_path=exporter)

            # A partial identity collector still hashes every input.
            req = root / "requirements.lock"
            req.write_text("# pinned\n")
            locker = root / "locker.py"
            locker.write_text("# locker\n")
            collected = collect_identities(lock, exporter, locker, req)
            self.assertEqual(
                hashlib.sha256(lock.read_bytes()).hexdigest(),
                collected["lock_sha256"])
            self.assertEqual(64, len(collected["requirements_sha256"]))


class ReplayComparatorTests(unittest.TestCase):
    """Contract for the Qwen3 real replay comparator (M1.10)."""

    def _step(self, index, selected_id, candidates, phase=None):
        step = {
            "j": index,
            "selected_id": selected_id,
            "candidates": candidates,
            "raw": {"candidates": candidates},
        }
        if phase is not None:
            step["phase"] = phase
        return step

    def _replay(self, steps, **overrides):
        value = {
            "profile": "qwen3-4b-4bit",
            "input_ids_sha256": "a" * 64,
            "steps": steps,
        }
        value.update(overrides)
        return value

    def test_first_mismatch_on_prefill(self):
        from tools.oracle.replay_qwen3 import compare_replays

        expected = self._replay([
            self._step(0, 804, [{"id": 804, "score": 6.5}], "prefill"),
        ])
        actual = self._replay([
            self._step(0, 657, [{"id": 657, "score": 6.5}], "prefill"),
        ])
        with self.assertRaisesRegex(ValueError, "output index 0"):
            compare_replays(expected, actual)

    def test_later_mismatch_names_the_output_index(self):
        from tools.oracle.replay_qwen3 import compare_replays

        expected = self._replay([
            self._step(0, 804, [{"id": 804, "score": 6.5}], "prefill"),
            self._step(1, 198, [{"id": 198, "score": 17.5}], "decode"),
            self._step(2, 16, [{"id": 16, "score": 14.06}], "decode"),
        ])
        actual = self._replay([
            self._step(0, 804, [{"id": 804, "score": 6.5}], "prefill"),
            self._step(1, 198, [{"id": 198, "score": 17.5}], "decode"),
            self._step(2, 220, [{"id": 220, "score": 14.06}], "decode"),
        ])
        with self.assertRaisesRegex(ValueError, "output index 2"):
            compare_replays(expected, actual)

    def test_unequal_output_lengths_rejected_before_comparison(self):
        from tools.oracle.replay_qwen3 import compare_replays

        expected = self._replay([
            self._step(0, 804, [{"id": 804, "score": 6.5}], "prefill"),
            self._step(1, 198, [{"id": 198, "score": 17.5}], "decode"),
        ])
        actual = self._replay([
            self._step(0, 804, [{"id": 804, "score": 6.5}], "prefill"),
        ])
        with self.assertRaisesRegex(ValueError, "output length mismatch"):
            compare_replays(expected, actual)

    def test_equal_rounded_scores_with_unequal_ids_fail(self):
        from tools.oracle.replay_qwen3 import compare_replays

        expected = self._replay([
            self._step(0, 16, [{"id": 16, "score": 14.06250}], "decode"),
        ])
        actual = self._replay([
            self._step(0, 16, [{"id": 220, "score": 14.06251}], "decode"),
        ])
        with self.assertRaisesRegex(ValueError,
                                    "equal rounded scores with unequal IDs"):
            compare_replays(expected, actual)

    def test_identical_prefix_followed_by_eos_passes(self):
        from tools.oracle.replay_qwen3 import compare_replays

        expected = self._replay([
            self._step(0, 804, [{"id": 804, "score": 6.5}], "prefill"),
            self._step(1, 151645, [{"id": 151645, "score": 20.0}], "decode"),
        ])
        actual = self._replay([
            self._step(0, 804, [{"id": 804, "score": 6.5}], "prefill"),
            self._step(1, 151645, [{"id": 151645, "score": 20.0}], "decode"),
        ])
        self.assertTrue(compare_replays(expected, actual))

    def test_empty_candidate_list_rejected(self):
        from tools.oracle.replay_qwen3 import compare_replays

        expected = self._replay([
            self._step(0, 16, [{"id": 16, "score": 14.0625},
                               {"id": 220, "score": 14.0625}], "decode"),
        ])
        actual = self._replay([
            self._step(0, 16, [], "decode"),
        ])
        with self.assertRaisesRegex(ValueError, "must be nonempty"):
            compare_replays(expected, actual)

    def test_truncated_candidate_list_rejected(self):
        from tools.oracle.replay_qwen3 import compare_replays

        expected = self._replay([
            self._step(0, 16, [{"id": 16, "score": 14.0625},
                               {"id": 220, "score": 14.0625}], "decode"),
        ])
        actual = self._replay([
            self._step(0, 16, [{"id": 16, "score": 14.0625}], "decode"),
        ])
        with self.assertRaisesRegex(ValueError, "candidate count mismatch"):
            compare_replays(expected, actual)

    def test_identity_mismatches_rejected_before_step_compare(self):
        from tools.oracle.replay_qwen3 import compare_replays

        base = self._replay([
            self._step(0, 804, [{"id": 804, "score": 6.5}], "prefill"),
        ])
        with self.assertRaisesRegex(ValueError, "profile mismatch"):
            compare_replays(base, self._replay(base["steps"],
                                               profile="qwen2.5-1.5b-instruct-4bit"))
        with self.assertRaisesRegex(ValueError, "input_ids_sha256 mismatch"):
            compare_replays(base, self._replay(base["steps"],
                                               input_ids_sha256="b" * 64))
        with self.assertRaisesRegex(ValueError, "step index mismatch"):
            bad = self._replay([self._step(1, 804,
                                           [{"id": 804, "score": 6.5}],
                                           "prefill")])
            compare_replays(base, bad)


if __name__ == "__main__":
    unittest.main()
