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

"""Portable regressions for the pinned real-model snapshot lock."""

import hashlib
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
REVISION = "1" * 40
LICENSE_REVISION = "2" * 40
REPOSITORY = "example/model"
LICENSE_URL = f"https://huggingface.co/{REPOSITORY}/blob/{LICENSE_REVISION}/LICENSE"


def write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


class RealModelLockContract(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.workspace = Path(temp.name)
        self.root = self.workspace / "model"
        self.root.mkdir()
        self.source = self.workspace / "source.json"
        self.output = self.workspace / "lock.json"
        self.license_path = self.workspace / "LICENSE"
        self.license_path.write_bytes(b"Apache License 2.0 test fixture\n")
        write_json(self.root / "config.json", {
            "model_type": "qwen2",
            "hidden_size": 64,
            "intermediate_size": 64,
            "vocab_size": 128,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "max_position_embeddings": 16,
            "tie_word_embeddings": True,
            "quantization": {"group_size": 64, "bits": 4},
            "torch_dtype": "bfloat16",
            "bos_token_id": 1,
            "eos_token_id": 2,
        })
        write_json(self.root / "tokenizer.json", {
            "normalizer": {"type": "NFC"},
            "pre_tokenizer": {"type": "ByteLevel"},
            "decoder": {"type": "ByteLevel"},
            "model": {"type": "BPE", "byte_fallback": False, "vocab": {}, "merges": []},
            "added_tokens": [
                {"content": "<|endoftext|>", "id": 1, "special": True},
                {"content": "<|im_end|>", "id": 2, "special": True},
            ],
        })
        write_json(self.root / "tokenizer_config.json", {
            "chat_template": "{{ messages[0].content }}",
            "add_bos_token": False,
            "pad_token": "<|endoftext|>",
            "eos_token": "<|im_end|>",
        })
        self.header = {}
        data_end = 0

        def add(name, dtype, shape):
            nonlocal data_end
            begin = data_end
            data_end += math.prod(shape) * (4 if dtype == "U32" else 2)
            self.header[name] = {
                "dtype": dtype, "shape": shape, "data_offsets": [begin, data_end]
            }

        def add_packed(module, rows):
            add(module + ".weight", "U32", [rows, 8])
            add(module + ".scales", "F16", [rows, 1])
            add(module + ".biases", "F16", [rows, 1])

        add_packed("model.embed_tokens", 128)
        add("model.norm.weight", "F16", [64])
        for norm in ("input_layernorm", "post_attention_layernorm"):
            add(f"model.layers.0.{norm}.weight", "F16", [64])
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            module = f"model.layers.0.self_attn.{proj}"
            add_packed(module, 64)
            if proj != "o_proj":
                add(module + ".bias", "F16", [64])
        for proj in ("gate_proj", "up_proj", "down_proj"):
            add_packed(f"model.layers.0.mlp.{proj}", 64)
        self.data = bytes(data_end)
        self.shard = "model.safetensors"
        self.index = "model.safetensors.index.json"
        self.write_weights()
        self.write_index()
        self.write_source()

    def write_weights(self):
        header = json.dumps(self.header).encode()
        (self.root / self.shard).write_bytes(
            len(header).to_bytes(8, "little") + header + self.data
        )

    def write_index(self):
        write_json(self.root / self.index, {
            "metadata": {"total_size": len(self.data)},
            "weight_map": {name: self.shard for name in self.header}
        })

    def write_source(self):
        files = []
        for path in sorted(self.root.iterdir()):
            data = path.read_bytes()
            checksum = (
                {"published_sha256": hashlib.sha256(data).hexdigest()}
                if path.name == self.shard
                else {"published_git_blob": hashlib.sha1(
                    f"blob {len(data)}\0".encode() + data, usedforsecurity=False
                ).hexdigest()}
            )
            files.append({"path": path.name, "bytes": len(data), **checksum})
        write_json(self.source, {
            "id": "test-qwen2",
            "repository": REPOSITORY,
            "revision": REVISION,
            "license_revision": LICENSE_REVISION,
            "license_sha256": hashlib.sha256(self.license_path.read_bytes()).hexdigest(),
            "license_id": "Apache-2.0",
            "license_url": LICENSE_URL,
            "repository_license": "Apache-2.0",
            "files": files,
        })

    def locker(self, *args):
        return subprocess.run(
            [sys.executable, "-m", "tools.convert.lock_model", *map(str, args)],
            cwd=REPO_ROOT, capture_output=True, text=True, check=False,
        )

    def lock(self, revision=REVISION, *, license_id="Apache-2.0", license_url=LICENSE_URL):
        return self.locker(
            "lock", "--model-root", self.root, "--out", self.output,
            "--id", "test-qwen2", "--repository", REPOSITORY,
            "--revision", revision, "--resolved-commit", revision,
            "--license-spdx", license_id, "--license-source", license_url,
            "--source", self.source, "--license-file", self.license_path,
        )

    def test_fp16_companions_and_physical_offsets_come_from_header(self):
        result = self.lock()
        self.assertEqual(result.returncode, 0, result.stderr)
        lock = json.loads(self.output.read_text())
        self.assertIsNone(lock["config"]["reference_dtype"])
        self.assertEqual(lock["quantization"]["scales_dtype"], "float16")
        self.assertEqual(lock["quantization"]["biases_dtype"], "float16")
        by_name = {item["name"]: item for item in lock["tensor_inventory"]}
        embed = by_name["model.embed_tokens.weight"]
        self.assertEqual(embed["shape"], [128, 8])
        self.assertEqual(embed["logical_shape"], [128, 64])
        self.assertEqual(embed["data_offsets"], [0, 4096])
        self.assertEqual(embed["shard"], self.shard)
        self.assertNotIn("lm_head.weight", by_name)
        self.assertEqual(lock["tied_aliases"], [
            {"alias": "lm_head.weight", "target": "model.embed_tokens.weight"}
        ])

    def test_index_must_agree_with_physical_shard(self):
        name = "model.embed_tokens.weight"
        index = json.loads((self.root / self.index).read_text())
        index["weight_map"][name] = "different.safetensors"
        write_json(self.root / self.index, index)
        self.write_source()
        result = self.lock()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(self.index, result.stderr)
        self.assertIn(name, result.stderr)
        self.assertFalse(self.output.exists())

    def test_header_rejects_wrong_tensor_byte_length(self):
        name = "model.embed_tokens.weight"
        self.header[name]["data_offsets"][1] -= 4
        self.write_weights()
        self.write_source()
        result = self.lock()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(name, result.stderr)
        self.assertIn("byte length", result.stderr)

    def test_index_size_must_match_tensor_bytes(self):
        index = json.loads((self.root / self.index).read_text())
        index["metadata"]["total_size"] -= 1
        write_json(self.root / self.index, index)
        self.write_source()
        result = self.lock()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(self.index + "#metadata.total_size", result.stderr)

    def test_physical_tied_head_is_not_silently_dropped(self):
        name = "lm_head.weight"
        self.header[name] = {
            "dtype": "U32", "shape": [128, 8],
            "data_offsets": [len(self.data), len(self.data) + 4096],
        }
        self.data += b"\x01" * 4096
        self.write_weights()
        self.write_index()
        self.write_source()
        result = self.lock()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(name, result.stderr)

    def test_verify_identifies_modified_file(self):
        result = self.lock()
        self.assertEqual(result.returncode, 0, result.stderr)
        result = self.locker("verify", "--lock", self.output, "--model-root", self.root)
        self.assertEqual(result.returncode, 0, result.stderr)
        path = self.root / "tokenizer_config.json"
        path.write_bytes(path.read_bytes().replace(b"messages", b"metadata"))
        result = self.locker("verify", "--lock", self.output, "--model-root", self.root)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(path.name, result.stderr)

    def test_mutable_revision_cannot_lock(self):
        result = self.lock("main")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("immutable", result.stderr)

    def test_source_identity_names_the_requested_profile(self):
        source = json.loads(self.source.read_text())
        source["id"] = "different-profile"
        write_json(self.source, source)
        result = self.lock()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("profile", result.stderr)

    def test_source_files_require_valid_published_checksums(self):
        for replacement in ({}, {"published_sha256": "1" * 63},
                            {"published_git_blob": "Z" * 40}):
            with self.subTest(checksum=replacement):
                self.write_source()
                source = json.loads(self.source.read_text())
                entry = next(row for row in source["files"] if row["path"] == "tokenizer.json")
                del entry["published_git_blob"]
                entry.update(replacement)
                write_json(self.source, source)
                result = self.lock()
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("tokenizer.json: expected a published", result.stderr)

    def test_license_spdx_and_url_must_match_the_descriptor(self):
        for arguments in ({"license_id": "MIT"}, {"license_url": LICENSE_URL + ".wrong"}):
            with self.subTest(arguments=arguments):
                result = self.lock(**arguments)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("LICENSE:", result.stderr)

    def test_real_runtime_quantization_has_no_per_module_overrides(self):
        path = self.root / "config.json"
        config = json.loads(path.read_text())
        config["quantization"]["model.layers.0.self_attn.q_proj"] = {"bits": 8}
        write_json(path, config)
        self.write_source()
        result = self.lock()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("config.json#quantization.model.layers.0.self_attn.q_proj", result.stderr)

    def test_real_runtime_rejects_activation_and_nested_quantization_overrides(self):
        path = self.root / "config.json"
        config = json.loads(path.read_text())
        for field, value in (("quantize_activations", True),
                             ("text_config", {"quantization_config": {"bits": 8}})):
            with self.subTest(field=field):
                write_json(path, {**config, field: value})
                self.write_source()
                result = self.lock()
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(f"config.json#{field}", result.stderr)

    def test_real_runtime_requires_canonical_affine4_group64_packing(self):
        path = self.root / "config.json"
        config = json.loads(path.read_text())
        for field, value in (("group_size", 32), ("bits", 8), ("bits", 4.0),
                             ("mode", "mxfp4"), ("pack_order", "high-nibble-first")):
            with self.subTest(field=field, value=value):
                invalid = {**config, "quantization": {**config["quantization"], field: value}}
                write_json(path, invalid)
                self.write_source()
                result = self.lock()
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(f"config.json#quantization.{field}", result.stderr)


if __name__ == "__main__":
    unittest.main()
