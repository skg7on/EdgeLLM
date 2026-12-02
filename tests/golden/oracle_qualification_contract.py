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

"""Portable tests for numerical oracle fixture qualification."""

import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


class OracleQualificationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.reference = self.root / "reference"
        self.candidate = self.root / "candidate"
        self.tolerances = {
            "schema_version": 1,
            "status": "PASS",
            "profile": "tiny-gqa",
            "boundaries": {
                "float32": {
                    "activation": {"atol": 0.03125, "rtol": 0.03125},
                    "logits": {"atol": 0.015625, "rtol": 0.0},
                }
            },
        }

    def fixture(self, root, *, activation=(1.0,), logits=(2.0, 1.0, 0.0),
                profile="tiny-gqa", dtype="float32", decode=True):
        root.mkdir(parents=True)
        stages = [("prefill-1", "activation", activation), ("prefill-1", "logits", logits)]
        steps = [{"case": "short", "step": "prefill-1", "phase": "prefill",
                  "input_ids": [2, 3], "frontier": True}]
        if decode:
            steps.append({"case": "short", "step": "decode-1", "phase": "decode",
                          "input_ids": [0], "frontier": True})
            stages.append(("decode-1", "logits", (4.0, 1.0, 0.0)))
        arrays = []
        for step, boundary, values in stages:
            payload = f"{step}-{boundary}.f32"
            content = struct.pack(f"<{len(values)}f", *values)
            (root / payload).write_bytes(content)
            arrays.append({
                "case": "short", "step": step, "layer": None, "boundary": boundary,
                "reference_dtype": dtype if boundary == "activation" else "float32",
                "axes": ["vocab" if boundary == "logits" else "feature"],
                "shape": [len(values)], "source_shape": [len(values)], "indices": [None],
                "payload": payload, "sha256": hashlib.sha256(content).hexdigest(),
            })
        self.write_receipt(root, {
            "schema_version": 1, "profile": profile,
            "identities": {"manifest_sha256": "first"}, "runtime": {"device": "gpu"},
            "text_cases": [{"id": "short", "input_ids": [2, 3]}],
            "steps": steps, "arrays": arrays,
        })

    def write_receipt(self, root, receipt):
        manifest = root / "fixture.json"
        manifest.write_text(json.dumps(receipt), encoding="utf-8")
        if root == self.reference:
            self.tolerances["anchor_fixture_sha256"] = hashlib.sha256(manifest.read_bytes()).hexdigest()

    def verify(self):
        from tools.oracle.qualify_fixtures import compare

        return compare(self.reference, self.candidate, self.tolerances)

    def cli(self, *args):
        repo = Path(__file__).resolve().parents[2]
        return subprocess.run(
            [sys.executable, "-m", "tools.oracle.qualify_fixtures", *map(str, args)],
            capture_output=True, text=True, cwd=repo,
        )

    def test_elementwise_bound_includes_equality(self):
        self.fixture(self.reference)
        self.fixture(self.candidate, activation=(1.0625,))
        self.assertEqual(self.verify()["status"], "PASS")

    def test_elementwise_failure_identifies_first_coordinate(self):
        self.fixture(self.reference)
        self.fixture(self.candidate, activation=(1.125,))
        report = self.verify()
        first = report["first_divergence"]
        self.assertEqual(report["status"], "FAIL")
        self.assertEqual(first["code"], "VALUE_MISMATCH")
        self.assertEqual(
            [first[key] for key in ("profile", "case", "step", "layer", "boundary", "index")],
            ["tiny-gqa", "short", "prefill-1", None, "activation", [0]],
        )

    def test_metadata_and_payload_mutations_fail(self):
        self.fixture(self.reference)
        mutations = [
            ("shape", lambda r: (r["arrays"][0].update(shape=[2], source_shape=[2]))),
            ("axes", lambda r: r["arrays"][0].update(axes=["changed"])),
            ("indices", lambda r: r["arrays"][0].update(indices=[[0]])),
            ("sha256", lambda r: r["arrays"][0].update(sha256="0" * 64)),
            ("identities", lambda r: r["identities"].update(manifest_sha256="second")),
            ("input_ids", lambda r: r["steps"][0].update(input_ids=[3, 2])),
            ("reference_dtype", lambda r: r["arrays"][0].update(reference_dtype="float16")),
            ("arrays", lambda r: r.update(arrays=r["arrays"][1:])),
        ]
        for index, (field, mutate) in enumerate(mutations):
            with self.subTest(field=field):
                self.candidate = self.root / f"candidate-{index}"
                self.fixture(self.candidate)
                receipt = json.loads((self.candidate / "fixture.json").read_text())
                mutate(receipt)
                self.write_receipt(self.candidate, receipt)
                report = self.verify()
                self.assertEqual(report["status"], "FAIL")
                self.assertIn(field, report["first_divergence"]["field"])

    def test_nonfinite_payload_fails_with_index(self):
        self.fixture(self.reference)
        self.fixture(self.candidate, activation=(float("nan"),))
        first = self.verify()["first_divergence"]
        self.assertEqual(first["code"], "NONFINITE_VALUE")
        self.assertEqual(first["index"], [0])

    def test_missing_bfloat16_boundary_tolerance_names_dtype_and_boundary(self):
        self.fixture(self.reference, dtype="bfloat16")
        self.fixture(self.candidate, dtype="bfloat16")
        first = self.verify()["first_divergence"]
        self.assertEqual(first["code"], "MISSING_TOLERANCE")
        self.assertEqual(first["reference_dtype"], "bfloat16")
        self.assertEqual(first["boundary"], "activation")

    def test_verify_requires_explicit_passing_bound_table_for_the_same_anchor(self):
        self.fixture(self.reference)
        self.fixture(self.candidate)
        for field in ("status", "anchor_fixture_sha256"):
            with self.subTest(field=field):
                original = self.tolerances.pop(field)
                report = self.verify()
                self.assertEqual(report["status"], "FAIL")
                self.assertEqual(report["first_divergence"]["field"], field)
                self.tolerances[field] = original
        self.tolerances["anchor_fixture_sha256"] = "0" * 64
        self.assertEqual(self.verify()["first_divergence"]["field"], "anchor_fixture_sha256")

    def test_stable_logits_agree(self):
        self.fixture(self.reference)
        self.fixture(self.candidate)
        row = self.verify()["logits"][0]
        self.assertEqual(row["classification"], "stable")
        self.assertEqual(row["reference_top2"], [0, 1])
        self.assertEqual(row["reference_top2_values"], [2.0, 1.0])
        self.assertEqual(row["candidate_top2_values"], [2.0, 1.0])
        self.assertEqual(row["margin"], 1.0)

    def test_near_tie_flip_is_numeric_control(self):
        self.fixture(self.reference, logits=(1.0, 0.9921875, 0.0))
        self.fixture(self.candidate, logits=(0.9921875, 1.0, 0.0))
        report = self.verify()
        row = report["logits"][0]
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(row["classification"], "diagnostic")
        self.assertEqual(row["candidate_top2"], [1, 0])
        self.assertFalse(row["top1_agreement"])

    def test_logits_ties_use_lowest_token_id(self):
        self.fixture(self.reference, logits=(1.0, 1.0, 0.0))
        self.fixture(self.candidate, logits=(1.0, 1.0, 0.0))
        row = self.verify()["logits"][0]
        self.assertEqual(row["reference_top2"], [0, 1])
        self.assertEqual(row["margin"], 0.0)
        self.assertEqual(row["classification"], "diagnostic")

    def repeated(self, activations, **options):
        calibration, holdout = self.root / "calibration", self.root / "holdout"
        for number, activation in enumerate(activations, 1):
            group = calibration if number <= 3 else holdout
            self.fixture(group / f"r{number:02}", activation=activation, **options)
        return calibration, holdout

    def test_calibration_freezes_independent_absolute_and_relative_errors(self):
        from tools.oracle.qualify_fixtures import freeze

        calibration, holdout = self.repeated([
            (1.0, 2.0), (1.03125, 2.125), (0.96875, 1.875),
            (1.125, 2.5), (1.125, 2.5), (1.125, 2.5),
        ])
        table = freeze(calibration, holdout)
        row = table["boundaries"]["float32"]["activation"]
        self.assertEqual(table["status"], "PASS")
        self.assertEqual(row["atol"], 0.125)
        self.assertEqual(row["rtol"], 0.25)
        self.assertEqual(row["calibration"]["count"], 4)
        self.assertEqual(row["calibration"]["max_absolute_error"], 0.125)
        self.assertEqual(row["calibration"]["max_relative_error"], 0.0625)
        self.assertAlmostEqual(row["calibration"]["rms_error"], 0.09110862335695782)
        self.assertEqual(list(table["stable_frontiers"]), ["prefill", "decode"])
        self.assertEqual(len(table["holdout"]), 3)

    def test_failed_holdout_preserves_existing_tolerance_table(self):
        calibration, holdout = self.repeated([(1.0,)] * 3 + [(1.5,)] + [(1.0,)] * 2)
        output = self.root / "tolerances.json"
        output.write_text("previous calibration\n", encoding="utf-8")
        result = self.cli("freeze", "--calibration", calibration, "--holdout", holdout,
                          "--out", output)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("VALUE_MISMATCH", result.stderr)
        self.assertIn("r04", result.stderr)
        self.assertEqual(output.read_text(), "previous calibration\n")

    def test_qwen25_requires_evidenced_stable_decode_frontier(self):
        calibration, holdout = self.repeated(
            [(1.0,)] * 6, profile="qwen2.5-1.5b-instruct", decode=False,
        )
        output = self.root / "tolerances.json"
        result = self.cli("freeze", "--calibration", calibration, "--holdout", holdout,
                          "--out", output)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("MISSING_STABLE_FRONTIER", result.stderr)
        self.assertIn("decode", result.stderr)
        self.assertFalse(output.exists())

    def test_verify_failed_report_is_readable_and_returns_nonzero(self):
        self.fixture(self.reference)
        self.fixture(self.candidate, activation=(1.125,))
        tolerances = self.root / "tolerances.json"
        tolerances.write_text(json.dumps(self.tolerances), encoding="utf-8")
        output = self.root / "report.json"
        result = self.cli("verify", "--reference", self.reference, "--candidate", self.candidate,
                          "--tolerances", tolerances, "--out", output)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("VALUE_MISMATCH", result.stderr)
        report = json.loads(output.read_text())
        self.assertEqual(report["schema_version"], 1)
        self.assertEqual(report["first_divergence"]["boundary"], "activation")

    def add_greedy_and_forced_history(self, root, *, first_token):
        receipt = json.loads((root / "fixture.json").read_text())
        steps = receipt["steps"]
        steps[0].update(oracle_top1=first_token, emitted_token=first_token)
        steps[1].update(oracle_top1=0, emitted_token=0, input_ids=[first_token])
        steps.extend([
            dict(steps[0], case="forced", teacher_forced=True, emitted_token=2),
            dict(steps[1], case="forced", teacher_forced=True, input_ids=[2]),
        ])
        twins = []
        for entry in receipt["arrays"]:
            twin = dict(entry, case="forced", payload="forced-" + entry["payload"])
            (root / twin["payload"]).write_bytes((root / entry["payload"]).read_bytes())
            twins.append(twin)
        receipt["arrays"].extend(twins)
        self.write_receipt(root, receipt)

    def test_near_tie_changed_history_stops_greedy_and_checks_forced_twin(self):
        self.fixture(self.reference, logits=(1.0, 0.9921875, 0.0))
        self.fixture(self.candidate, logits=(0.9921875, 1.0, 0.0))
        self.add_greedy_and_forced_history(self.reference, first_token=0)
        self.add_greedy_and_forced_history(self.candidate, first_token=1)

        report = self.verify()

        self.assertEqual(report["status"], "FAIL")
        self.assertEqual(report["first_divergence"]["field"], "steps.emitted_token")
        stopped = report["stopped_trajectories"][0]
        self.assertEqual(stopped["teacher_forced_twins"], [{"case": "forced", "status": "PASS"}])
        self.assertEqual({(row["case"], row["step"]) for row in report["logits"]},
                         {("short", "prefill-1"), ("forced", "prefill-1"), ("forced", "decode-1")})

    def test_reordered_case_steps_change_the_receipt(self):
        for root in (self.reference, self.candidate):
            self.fixture(root)
            self.add_greedy_and_forced_history(root, first_token=0)
        receipt = json.loads((self.candidate / "fixture.json").read_text())
        receipt["steps"] = receipt["steps"][2:] + receipt["steps"][:2]
        self.write_receipt(self.candidate, receipt)
        self.assertEqual(self.verify()["first_divergence"]["field"], "steps.order")

    def test_removing_observed_top_token_changes_the_receipt(self):
        for root in (self.reference, self.candidate):
            self.fixture(root)
            self.add_greedy_and_forced_history(root, first_token=0)
        receipt = json.loads((self.candidate / "fixture.json").read_text())
        del receipt["steps"][0]["oracle_top1"]
        self.write_receipt(self.candidate, receipt)
        self.assertEqual(self.verify()["first_divergence"]["field"], "steps.oracle_top1")

    def test_invalid_tolerance_json_still_writes_a_diagnostic_report(self):
        self.fixture(self.reference)
        self.fixture(self.candidate)
        tolerances = self.root / "tolerances.json"
        tolerances.write_text('{"schema_version": NaN}', encoding="utf-8")
        output = self.root / "report.json"
        result = self.cli("verify", "--reference", self.reference, "--candidate", self.candidate,
                          "--tolerances", tolerances, "--out", output)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("tolerances.json#file", result.stderr)
        report = json.loads(output.read_text())
        self.assertEqual(report["first_divergence"]["code"], "INVALID_JSON")
        self.assertEqual(report["first_divergence"]["artifact"], "tolerances.json")

    def real_fixture(self, root, *, complete=True, qwen3=False):
        root.mkdir(parents=True)
        profile = "qwen3-4b-4bit" if qwen3 else "qwen2.5-1.5b-instruct-4bit"
        layers = [0, 18, 35] if qwen3 else [0, 14, 27]
        hidden, q_heads, kv_heads = (2560, 32, 8) if qwen3 else (1536, 12, 2)
        steps = [
            {"case": "short", "step": "prefill-0", "phase": "prefill", "input_ids": [2, 3],
             "query_positions": [0, 1], "prompt_len": 2, "committed_kv": 2, "history_len": 3,
             "emitted": 1, "emitted_token": 0, "oracle_top1": 0, "frontier": True,
             "teacher_forced": False},
            {"case": "short", "step": "decode-0", "phase": "decode", "input_ids": [0],
             "query_positions": [2], "prompt_len": 2, "committed_kv": 3, "history_len": 4,
             "emitted": 2, "emitted_token": 0, "oracle_top1": 0, "frontier": True,
             "teacher_forced": False},
        ]
        arrays = []
        for step in steps:
            query = len(step["input_ids"])
            committed = step["committed_kv"]
            boundaries = [(None, "logits", ["Vocab"], [151936], [None])]
            query_indices = [0, 1] if query == 2 else [0]
            hidden_pick = [0, 1, hidden // 2, hidden - 1]
            if complete:
                boundaries.extend(
                    (None, boundary, ["B", "Q", "D"], [1, query, hidden], [[0], query_indices, hidden_pick])
                    for boundary in ("embedding", "final_norm")
                )
                for layer in layers:
                    for boundary in ("attn_norm", "attn_before_o_proj", "attn_out", "residual1",
                                     "ffn_norm", "ffn_out", "residual2"):
                        width = q_heads * 128 if boundary == "attn_before_o_proj" else hidden
                        boundaries.append((layer, boundary, ["B", "Q", "D"], [1, query, width],
                                           [[0], query_indices, [0, 1, width // 2, width - 1]]))
                    for head, axis, size in (("q", "Hq", q_heads), ("k", "Hkv", kv_heads)):
                        for edge in ("before", "after"):
                            boundaries.append((layer, f"{head}_{edge}_rope", ["B", axis, "Q", "D"],
                                               [1, size, query, 128],
                                               [[0], [0, size - 1], query_indices, [0, 1, 64, 127]]))
                    for boundary in ("k_cache", "v_cache"):
                        boundaries.append((layer, boundary, ["B", "Hkv", "K", "D"],
                                           [1, kv_heads, committed, 128],
                                           [[0], [0, kv_heads - 1], list(range(committed)), [0, 1, 64, 127]]))
            for layer, boundary, axes, source_shape, indices in boundaries:
                payload = f"{step['step']}-{layer}-{boundary}.f32"
                shape = [size if pick is None else len(pick) for size, pick in zip(source_shape, indices)]
                count = 1
                for size in shape:
                    count *= size
                content = struct.pack("<f", 2.0) + b"\0" * (4 * (count - 1))
                (root / payload).write_bytes(content)
                arrays.append({
                    "case": "short", "step": step["step"], "layer": layer, "boundary": boundary,
                    "reference_dtype": "float32", "axes": axes, "shape": shape, "source_shape": source_shape,
                    "indices": indices, "payload": payload, "sha256": hashlib.sha256(content).hexdigest(),
                })
        self.write_receipt(root, {
            "schema_version": 1, "profile": profile,
            "runtime": {"device": "gpu", "platform": "macOS-26.1-arm64-arm-64bit",
                        "python": "3.14.8", "wheels": {"mlx": "0.30.5", "mlx-lm": "0.30.6"}},
            "identities": {
                "lock_sha256": "a" * 64, "cases_sha256": "b" * 64, "requirements_sha256": "c" * 64,
                "exporter_sha256": "d" * 64, "components": {"manifest_sha256": "sha256:" + "e" * 64},
            },
            "text_cases": [{"id": "short", "input_ids": [2, 3]}], "steps": steps, "arrays": arrays,
        })

    def test_six_identically_truncated_real_runs_cannot_freeze(self):
        calibration, holdout = self.root / "calibration", self.root / "holdout"
        for number in range(1, 7):
            runs = calibration if number <= 3 else holdout
            self.real_fixture(runs / f"r{number:02}", complete=False)
        output = self.root / "tolerances.json"
        result = self.cli("freeze", "--calibration", calibration, "--holdout", holdout, "--out", output)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("MISSING_BOUNDARY", result.stderr)
        self.assertIn("embedding", result.stderr)
        self.assertFalse(output.exists())

    def test_shipped_profiles_reject_changed_capture_contract(self):
        from tools.oracle.qualify_fixtures import read_fixture

        for qwen3 in (False, True):
            with self.subTest(qwen3=qwen3):
                root = self.root / f"qwen-{qwen3}"
                self.real_fixture(root, qwen3=qwen3)
                fixture = read_fixture(root)
                self.assertEqual(len(fixture.arrays), 84)
        root = self.root / "qwen-False"
        baseline = json.loads((root / "fixture.json").read_text())
        def cache(receipt):
            return next(entry for entry in receipt["arrays"]
                        if entry["boundary"] == "k_cache" and entry["step"] == "decode-0")
        mutations = [
            ("identities.exporter_sha256", lambda r: r["identities"].pop("exporter_sha256")),
            ("runtime.device", lambda r: r["runtime"].update(device="cpu")),
            ("runtime.platform", lambda r: r["runtime"].pop("platform")),
            ("runtime.wheels", lambda r: r["runtime"].update(wheels={})),
            ("steps.query_positions", lambda r: r["steps"][1].update(query_positions=[3])),
            ("steps.committed_kv", lambda r: r["steps"][1].update(committed_kv=4)),
            ("arrays.axes", lambda r: cache(r)["axes"].__setitem__(2, "Q")),
            ("arrays.source_shape", lambda r: cache(r)["source_shape"].__setitem__(2, 4)),
            ("arrays.indices", lambda r: cache(r)["indices"].__setitem__(2, [1, 2, 0])),
            ("arrays.v_cache", lambda r: r["arrays"].pop(-1)),
        ]
        for field, mutate in mutations:
            with self.subTest(field=field):
                receipt = json.loads(json.dumps(baseline))
                mutate(receipt)
                self.write_receipt(root, receipt)
                with self.assertRaisesRegex(ValueError, field):
                    read_fixture(root)


if __name__ == "__main__":
    unittest.main()
