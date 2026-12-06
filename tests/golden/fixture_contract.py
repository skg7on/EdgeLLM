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

"""T-M0-03: model, tokenizer and oracle fixture contract.

The test drives the two offline tools as subprocesses so that it exercises the
same entry points an operator uses:

* ``tools/oracle/export_fixture.py`` regenerates the seeded tiny GQA fixture.
* ``tools/convert/lock_model.py`` validates model manifests and inventories.

Only the Python standard library is used, so the contract runs on Linux ARM64
CI as well as on the nominated Mac. The MLX numerical cross-check is a separate
test (``oracle_mlx_check.py``) because it depends on the optional MLX install.
"""

import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCHEMA = "edgellm.model-manifest/1"
REQUIRED_STAGES = (
    "embedding",
    "attn_norm",
    "q_rot",
    "k_rot",
    "v",
    "attn_out",
    "residual1",
    "ffn_norm",
    "gate",
    "up",
    "ffn_out",
    "residual2",
    "final_norm",
    "logits",
    "k_cache",
    "v_cache",
)
DTYPES = ("float32", "float16", "bfloat16")
MANIFEST_NAMES = ("tiny-gqa", "qwen2.5-1.5b-instruct", "qwen3-4b")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def repo_root_from_argv(argv):
    for index, arg in enumerate(argv):
        if arg == "--repo-root" and index + 1 < len(argv):
            return Path(argv[index + 1]).resolve()
    raise SystemExit(
        "usage: fixture_contract.py --repo-root <repository root>"
    )


REPO_ROOT_OVERRIDE = None


class FixtureContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.repo_root = REPO_ROOT_OVERRIDE or repo_root_from_argv(sys.argv)
        cls.generator = cls.repo_root / "tools" / "oracle" / "export_fixture.py"
        cls.locker = cls.repo_root / "tools" / "convert" / "lock_model.py"
        cls.manifest_dir = cls.repo_root / "fixtures" / "manifests"
        cls.fixture_dir = cls.repo_root / "fixtures" / "tiny-gqa"
        cls.doc = cls.repo_root / "docs" / "model-support.md"

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="edgellm-m003-")
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    # Helpers -------------------------------------------------------------

    def run_tool(self, script, *args, expect=0):
        command = [sys.executable, "-I", str(script), *[str(a) for a in args]]
        process = subprocess.run(
            command, capture_output=True, text=True, cwd=str(self.repo_root)
        )
        if expect is not None:
            self.assertEqual(
                process.returncode,
                expect,
                msg=(
                    f"command failed: {' '.join(command)}\n"
                    f"stdout:\n{process.stdout}\nstderr:\n{process.stderr}"
                ),
            )
        return process

    def generate(self, out, *extra, seed=20251202, expect=0):
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        return self.run_tool(
            self.generator,
            "generate",
            "--out",
            out,
            "--seed",
            seed,
            *extra,
            expect=expect,
        )

    def generate_manifest(self, out, *extra):
        self.generate(out, *extra)
        with open(Path(out) / "manifest.json", encoding="utf-8") as handle:
            return json.load(handle)

    def load_manifest(self, name):
        with open(self.manifest_dir / f"{name}.json", encoding="utf-8") as handle:
            return json.load(handle)

    # Contract ------------------------------------------------------------

    def test_all_manifests_validate(self):
        for name in MANIFEST_NAMES:
            path = self.manifest_dir / f"{name}.json"
            self.assertTrue(path.exists(), f"missing manifest {path}")
            process = self.run_tool(
                self.locker, "validate", "--manifest", path
            )
            self.assertEqual(process.returncode, 0, process.stderr)

    def test_tiny_fixture_regenerates_from_two_clean_directories(self):
        first = self.generate_manifest(self.tmp / "first")
        second = self.generate_manifest(self.tmp / "second")
        lock = self.load_manifest("tiny-gqa")
        self.assertEqual(first["digests"], second["digests"])
        self.assertEqual(
            first["digests"]["weight_sha256"],
            lock["digests"]["weight_sha256"],
        )
        self.assertEqual(
            first["digests"]["inventory_sha256"],
            lock["digests"]["inventory_sha256"],
        )

    def test_committed_fixture_matches_lock(self):
        lock = self.load_manifest("tiny-gqa")
        committed_path = self.fixture_dir / "manifest.json"
        self.assertTrue(committed_path.exists(), f"missing {committed_path}")
        with open(committed_path, encoding="utf-8") as handle:
            committed = json.load(handle)
        self.assertEqual(committed["digests"], lock["digests"])
        self.assertEqual(
            committed["oracle"]["tolerances"], lock["oracle"]["tolerances"]
        )

    def test_verify_mode_accepts_the_locked_manifest(self):
        out = self.tmp / "verify"
        out.mkdir()
        process = self.run_tool(
            self.generator,
            "verify",
            "--manifest",
            self.manifest_dir / "tiny-gqa.json",
            "--out",
            out,
        )
        self.assertEqual(process.returncode, 0, process.stderr)

    def test_token_ids_are_byte_exact(self):
        fixture = self.generate_manifest(self.tmp / "tokens")
        tokenizer = fixture["tokenizer"]
        by_name = {item["name"]: item for item in tokenizer["fixtures"]}
        hello = by_name["raw_hello"]["ids"]
        self.assertEqual(hello, [104, 101, 108, 108, 111])
        multilingual = "héllo 世界 🌍"
        self.assertEqual(
            by_name["multilingual"]["ids"],
            list(multilingual.encode("utf-8")),
        )
        self.assertEqual(
            by_name["templated_hello"]["ids"],
            [256, 259, 104, 101, 108, 108, 111, 257],
        )
        self.assertEqual(
            by_name["templated_empty"]["ids"], [256, 259, 257]
        )
        self.assertEqual(
            by_name["whitespace"]["ids"],
            list(" \t\n\r  ".encode("utf-8")),
        )
        self.assertEqual(
            by_name["added_token"]["ids"],
            [104, 105, 32, 259, 32, 116, 104, 101, 114, 101],
        )
        self.assertEqual(
            by_name["special_literal"]["ids"],
            list("<|eos|>".encode("utf-8")),
        )
        self.assertEqual(len(by_name["max_shape"]["ids"]), 64)
        self.assertGreater(len(by_name["nonzero_position"]["ids"]), 0)
        lock = self.load_manifest("tiny-gqa")
        locked = {item["name"]: item["ids"] for item in lock["tokenizer"]["fixtures"]}
        for name, ids in locked.items():
            self.assertEqual(by_name[name]["ids"], ids)

    def test_inventory_covers_every_tensor_or_declared_alias(self):
        lock = self.load_manifest("tiny-gqa")
        inventory = {item["name"] for item in lock["tensor_inventory"]}
        config = lock["config"]
        for layer in range(config["num_hidden_layers"]):
            prefix = f"model.layers.{layer}"
            for suffix in (
                "input_layernorm.weight",
                "self_attn.q_proj.weight",
                "self_attn.q_proj.scales",
                "self_attn.q_proj.biases",
                "self_attn.q_norm.weight",
                "self_attn.k_proj.weight",
                "self_attn.k_proj.scales",
                "self_attn.k_proj.biases",
                "self_attn.k_norm.weight",
                "self_attn.v_proj.weight",
                "self_attn.v_proj.scales",
                "self_attn.v_proj.biases",
                "self_attn.o_proj.weight",
                "self_attn.o_proj.scales",
                "self_attn.o_proj.biases",
                "post_attention_layernorm.weight",
                "mlp.gate_proj.weight",
                "mlp.gate_proj.scales",
                "mlp.gate_proj.biases",
                "mlp.up_proj.weight",
                "mlp.up_proj.scales",
                "mlp.up_proj.biases",
                "mlp.down_proj.weight",
                "mlp.down_proj.scales",
                "mlp.down_proj.biases",
            ):
                self.assertIn(
                    f"{prefix}.{suffix}",
                    inventory,
                    f"missing required tensor {prefix}.{suffix}",
                )
        for name in (
            "model.embed_tokens.weight",
            "model.embed_tokens.scales",
            "model.embed_tokens.biases",
            "model.norm.weight",
        ):
            self.assertIn(name, inventory)
        self.assertEqual(
            lock["tied_aliases"],
            [
                {
                    "alias": "lm_head.weight",
                    "target": "model.embed_tokens.weight",
                }
            ],
        )
        self.assertNotIn("lm_head.weight", inventory)

    def test_quantization_mutations_change_digests(self):
        base = self.generate_manifest(self.tmp / "quant-base")
        mutations = (
            ("--group-size", "16"),
            ("--bits", "8"),
            ("--pack-order", "high-nibble-first"),
        )
        for index, extra in enumerate(mutations):
            mutated = self.generate_manifest(
                self.tmp / f"quant-{index}", "--no-oracle", *extra
            )
            self.assertNotEqual(
                mutated["digests"]["weight_sha256"],
                base["digests"]["weight_sha256"],
                f"weight digest did not change for {extra}",
            )
            self.assertNotEqual(
                mutated["digests"]["quantization_sha256"],
                base["digests"]["quantization_sha256"],
                f"quantization digest did not change for {extra}",
            )
        mutated = self.generate_manifest(
            self.tmp / "quant-group", "--no-oracle", "--group-size", "16"
        )
        self.assertEqual(mutated["quantization"]["group_size"], 16)
        self.assertEqual(base["quantization"]["group_size"], 32)

    def test_tokenizer_mutation_changes_digest(self):
        base = self.generate_manifest(self.tmp / "tok-base", "--no-oracle")
        mutated = self.generate_manifest(
            self.tmp / "tok-mutated",
            "--no-oracle",
            "--tokenizer-normalization",
            "nfkc",
        )
        self.assertNotEqual(
            mutated["digests"]["tokenizer_sha256"],
            base["digests"]["tokenizer_sha256"],
        )
        self.assertNotEqual(
            mutated["digests"]["fixture_sha256"],
            base["digests"]["fixture_sha256"],
        )
        self.assertEqual(
            mutated["digests"]["weight_sha256"],
            base["digests"]["weight_sha256"],
            "tokenizer policy must not change weight hashes",
        )
        self.assertNotEqual(
            mutated["tokenizer"]["normalization"],
            base["tokenizer"]["normalization"],
        )

    def test_incomplete_inventory_fails_with_offending_artifact(self):
        missing = "model.layers.1.mlp.down_proj.weight"
        process = self.generate(
            self.tmp / "incomplete",
            "--no-oracle",
            "--drop-tensor",
            missing,
            expect=None,
        )
        self.assertNotEqual(process.returncode, 0)
        self.assertIn(missing, process.stderr)
        self.assertIn("inventory", process.stderr)

    def test_missing_lock_fails_with_offending_path(self):
        missing = self.tmp / "does-not-exist.json"
        out = self.tmp / "missing-lock-out"
        out.mkdir()
        process = self.run_tool(
            self.generator,
            "verify",
            "--manifest",
            missing,
            "--out",
            out,
            expect=None,
        )
        self.assertNotEqual(process.returncode, 0)
        self.assertIn(str(missing), process.stderr)

    def test_lock_rejects_safetensors_inventory_mismatch(self):
        root = self.tmp / "fake-model"
        root.mkdir()
        config = {
            "model_type": "qwen2",
            "vocab_size": 32,
            "hidden_size": 8,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 4,
            "intermediate_size": 16,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "max_position_embeddings": 16,
            "tie_word_embeddings": True,
            "attention_bias": True,
            "quantization": {"group_size": 8, "bits": 4},
        }
        (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
        header = {
            "model.bogus.weight": {
                "dtype": "F32",
                "shape": [4, 4],
                "data_offsets": [0, 64],
            }
        }
        encoded = json.dumps(header).encode("utf-8")
        payload = len(encoded).to_bytes(8, "little") + encoded + b"\0" * 64
        (root / "model.safetensors").write_bytes(payload)
        out = self.tmp / "fake-lock.json"
        process = self.run_tool(
            self.locker,
            "lock",
            "--model-root",
            root,
            "--out",
            out,
            "--id",
            "fake-model",
            "--repository",
            "example/fake-model",
            "--revision",
            "test-revision",
            "--license-spdx",
            "Apache-2.0",
            expect=None,
        )
        self.assertNotEqual(process.returncode, 0)
        self.assertIn("model.bogus.weight", process.stderr)
        self.assertIn("model.embed_tokens.weight", process.stderr)

    def test_qwen3_without_qk_norm_mapping_fails_naming_artifacts(self):
        source = self.load_manifest("qwen3-4b")
        filtered = dict(source)
        filtered["tensor_inventory"] = [
            item
            for item in source["tensor_inventory"]
            if not item["name"].endswith(("q_norm.weight", "k_norm.weight"))
        ]
        path = self.tmp / "qwen3-missing-qk-norm.json"
        path.write_text(json.dumps(filtered, indent=2), encoding="utf-8")
        process = self.run_tool(
            self.locker, "validate", "--manifest", path, expect=None
        )
        self.assertNotEqual(process.returncode, 0)
        self.assertIn("q_norm.weight", process.stderr)
        self.assertIn("k_norm.weight", process.stderr)

    def test_oracle_slices_cover_prefill_and_early_decode(self):
        lock = self.load_manifest("tiny-gqa")
        oracle = lock["oracle"]
        self.assertGreaterEqual(len(oracle["prefill"]), 4)
        self.assertGreaterEqual(len(oracle["decode"]), 3)
        for record in oracle["prefill"] + oracle["decode"]:
            self.assertIn("token_ids", record)
            self.assertIn("positions", record)
            self.assertEqual(
                len(record["token_ids"]), len(record["positions"])
            )
            stages = record["stages"]
            for stage in REQUIRED_STAGES:
                self.assertIn(stage, stages, f"missing stage {stage}")
            for layer in range(lock["config"]["num_hidden_layers"]):
                key = f"layers.{layer}"
                for stage in (
                    "q_rot",
                    "k_rot",
                    "v",
                    "attn_out",
                    "residual1",
                    "gate",
                    "up",
                    "ffn_out",
                    "residual2",
                    "k_cache",
                    "v_cache",
                ):
                    self.assertIn(
                        f"{key}.{stage}", stages, f"missing {key}.{stage}"
                    )
            self.assertIn("selection", record)
            for field in ("layer", "axes", "positions", "dims", "heads"):
                self.assertIn(field, record["selection"])

    def test_tolerances_and_margins_are_frozen(self):
        lock = self.load_manifest("tiny-gqa")
        tolerances = lock["oracle"]["tolerances"]
        for dtype in DTYPES:
            self.assertIn(dtype, tolerances)
            for stage in REQUIRED_STAGES:
                entry = tolerances[dtype][stage]
                self.assertGreater(entry["atol"], 0.0)
                self.assertGreaterEqual(entry["rtol"], 0.0)
        greedy = lock["oracle"]["greedy"]
        self.assertIn("top1_margin_min", greedy)
        self.assertGreater(greedy["top1_margin_min"], 0.0)
        self.assertIn("near_tie", greedy)
        self.assertIn("expected_argmax", greedy["near_tie"])
        self.assertEqual(greedy["near_tie"]["policy"], "lowest-index-wins")

    def test_real_manifests_record_unavailable_models_honestly(self):
        for name in ("qwen2.5-1.5b-instruct", "qwen3-4b"):
            manifest = self.load_manifest(name)
            self.assertEqual(manifest["license"]["spdx"], "Apache-2.0")
            status = manifest["availability"]["status"]
            self.assertIn(status, ("PASS", "NOT_RUN"))
            if status == "NOT_RUN":
                self.assertIsNone(manifest["digests"]["weight_sha256"])
                self.assertIsNone(manifest["digests"]["tokenizer_sha256"])
                self.assertEqual(
                    manifest["verification"]["real_model_files"], "NOT_RUN"
                )
                self.assertTrue(manifest["availability"]["reason"])
        self.assertTrue(self.doc.exists(), f"missing {self.doc}")
        text = self.doc.read_text(encoding="utf-8")
        self.assertIn("Qwen2.5-1.5B-Instruct", text)
        self.assertIn("Qwen3-4B", text)
        self.assertIn("NOT_RUN", text)


if __name__ == "__main__":
    # Capture and then remove our own argument before unittest parses argv.
    REPO_ROOT_OVERRIDE = repo_root_from_argv(sys.argv)
    remaining = []
    index = 1
    while index < len(sys.argv):
        if sys.argv[index] == "--repo-root":
            index += 2
            continue
        remaining.append(sys.argv[index])
        index += 1
    sys.argv = [sys.argv[0], *remaining]
    unittest.main(verbosity=2)
