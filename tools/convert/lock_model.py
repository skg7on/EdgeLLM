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

"""Lock, scaffold and validate EdgeLLM model manifests.

The tool is offline and uses only the Python standard library. It understands
the safetensors container directly (an 8-byte little-endian header length, a
JSON tensor index and a data blob), so an operator never needs ``safetensors``
or ``transformers`` installed.

Commands::

    lock_model.py lock --model-root DIR --out MANIFEST --id ID ...
    lock_model.py verify --lock MANIFEST --model-root DIR
    lock_model.py scaffold --config CONFIG --out MANIFEST --id ID ...
    lock_model.py validate --manifest MANIFEST

``lock`` verifies a local checkpoint, derives the complete tensor inventory and
records per-file hashes. ``scaffold`` writes an acquisition manifest for a model
that is pinned by architecture but not yet present locally; every unverified
field is null or ``NOT_RUN``. ``validate`` is the contract gate used by T-M0-03.
"""

import argparse
import hashlib
import json
import math
import os
import platform
import re
import struct
import sys
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

SCHEMA = "edgellm.model-manifest/1"
DEFAULT_QUANTIZATION = {
    "mode": "affine",
    "bits": 4,
    "group_size": 64,
    "pack_order": "low-nibble-first",
    "word_dtype": "uint32",
    "scales_dtype": "bfloat16",
    "biases_dtype": "bfloat16",
    "semantics": "w = q * scale + bias; q is unsigned in [0, 2^bits - 1]",
    "packing": "row-major, values_per_word = 32 / bits",
}
SAFETENSORS_DTYPES = {
    "F32": "float32",
    "F16": "float16",
    "BF16": "bfloat16",
    "I8": "int8",
    "U8": "uint8",
    "I16": "int16",
    "U16": "uint16",
    "I32": "int32",
    "U32": "uint32",
    "I64": "int64",
    "U64": "uint64",
    "BOOL": "bool",
}
SAFETENSORS_ITEM_SIZES = {
    "F32": 4, "F16": 2, "BF16": 2, "I8": 1, "U8": 1, "I16": 2,
    "U16": 2, "I32": 4, "U32": 4, "I64": 8, "U64": 8, "BOOL": 1,
}
MAX_SAFETENSORS_HEADER = 100_000_000
MODEL_INDEX = "model.safetensors.index.json"
REQUIRED_ASSETS = {"config.json", "tokenizer.json", "tokenizer_config.json"}
ASSET_ROLES = {
    ".gitattributes": "repository_metadata",
    "README.md": "model_card",
    "config.json": "config",
    MODEL_INDEX: "shard_index",
    "generation_config.json": "generation_config",
    "tokenizer.json": "tokenizer",
    "tokenizer_config.json": "tokenizer",
    "special_tokens_map.json": "tokenizer",
    "added_tokens.json": "tokenizer",
    "merges.txt": "tokenizer",
    "vocab.json": "tokenizer",
}
REAL_QUANTIZATION = {
    "bits": 4,
    "group_size": 64,
    "mode": "affine",
    "pack_order": "low-nibble-first",
}
QWEN_SPECIAL_TOKENS = {
    "eos": {"token": "<|im_end|>", "id": 151645},
    "pad": {"token": "<|endoftext|>", "id": 151643},
    "im_start": {"token": "<|im_start|>", "id": 151644},
}


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest_json(value):
    return (
        "sha256:" + hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()
    )


def digest_bytes(data):
    return "sha256:" + hashlib.sha256(data).hexdigest()


def digest_file(path):
    hasher = hashlib.sha256()
    size = 0
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(block)
            size += len(block)
    return "sha256:" + hasher.hexdigest(), size


def strict_json(data):
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key {key!r}")
            result[key] = value
        return result

    def reject_constant(value):
        raise ValueError(f"nonfinite JSON number {value!r}")

    if isinstance(data, bytes):
        data = data.decode("utf-8")
    return json.loads(data, object_pairs_hook=unique_object, parse_constant=reject_constant)


# ---------------------------------------------------------------------------
# Configuration and inventory derivation
# ---------------------------------------------------------------------------


def normalize_config(raw):
    architecture = raw.get("architecture")
    model_type = raw.get("model_type")
    if architecture is None:
        if model_type == "qwen3":
            architecture = "qwen3"
        elif model_type == "qwen2":
            architecture = "qwen2"
        elif model_type:
            architecture = str(model_type)
    if architecture not in ("qwen2", "qwen3"):
        raise ValueError(
            f"unsupported architecture {architecture!r}; expected qwen2 or qwen3"
        )
    hidden = int(raw["hidden_size"])
    heads = int(raw["num_attention_heads"])
    if "head_dim" in raw:
        # Qwen3 decouples head_dim from hidden_size / num_attention_heads.
        head_dim = int(raw["head_dim"])
    else:
        if hidden % heads != 0:
            raise ValueError(
                "hidden_size is not divisible by num_attention_heads"
            )
        head_dim = hidden // heads
    if head_dim <= 0:
        raise ValueError("head_dim must be positive")
    kv_heads = int(raw.get("num_key_value_heads", heads))
    if heads % kv_heads != 0:
        raise ValueError(
            "num_attention_heads must be divisible by num_key_value_heads"
        )
    qk_norm = bool(raw.get("qk_norm", architecture == "qwen3"))
    attention_bias = bool(raw.get("attention_bias", architecture == "qwen2"))
    return {
        "architecture": architecture,
        "vocab_size": int(raw["vocab_size"]),
        "hidden_size": hidden,
        "num_hidden_layers": int(raw["num_hidden_layers"]),
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "intermediate_size": int(raw["intermediate_size"]),
        "rms_norm_eps": float(raw["rms_norm_eps"]),
        "rope_theta": float(raw["rope_theta"]),
        "max_position_embeddings": int(raw["max_position_embeddings"]),
        "tie_word_embeddings": bool(raw.get("tie_word_embeddings", False)),
        "qk_norm": qk_norm,
        "attention_bias": attention_bias,
        "hidden_act": raw.get("hidden_act", "silu"),
        "norm_kind": "rmsnorm",
        "attention_kind": "gqa",
        "mlp_kind": "swiglu",
        "reference_dtype": "float32",
    }


def normalize_quantization(raw):
    if raw is None:
        raise ValueError(
            "model config has no quantization block; only affine-quantized "
            "checkpoints are supported by M0.03"
        )
    quantization = dict(DEFAULT_QUANTIZATION)
    for key in ("mode", "bits", "group_size", "pack_order"):
        if key in raw:
            quantization[key] = raw[key]
    if quantization["mode"] != "affine":
        raise ValueError(f"unsupported quantization mode {quantization['mode']!r}")
    bits = int(quantization["bits"])
    group_size = int(quantization["group_size"])
    if bits not in (2, 4, 8):
        raise ValueError(f"unsupported quantization bits {bits}")
    if group_size <= 0 or group_size % (32 // bits) != 0:
        raise ValueError(
            f"group_size {group_size} must be a positive multiple of {32 // bits}"
        )
    for dtype_key in ("scales_dtype", "biases_dtype"):
        if dtype_key in raw:
            quantization[dtype_key] = raw[dtype_key]
    quantization.setdefault("word_dtype", "uint32")
    return quantization


def derive_inventory(config, quantization):
    hidden = config["hidden_size"]
    vocab = config["vocab_size"]
    layers = config["num_hidden_layers"]
    heads = config["num_attention_heads"]
    kv_heads = config["num_key_value_heads"]
    head_dim = config["head_dim"]
    intermediate = config["intermediate_size"]
    bits = int(quantization["bits"])
    group_size = int(quantization["group_size"])
    inventory = []

    def add_quantized(name, rows, cols):
        if cols % group_size != 0:
            raise ValueError(
                f"{name}: input size {cols} is not divisible by group_size "
                f"{group_size}"
            )
        parameter = name[: -len(".weight")]
        inventory.append(
            {
                "name": name,
                "dtype": quantization["word_dtype"],
                "shape": [rows, cols * bits // 32],
                "role": "packed_affine_weight",
                "quantized": True,
            }
        )
        inventory.append(
            {
                "name": f"{parameter}.scales",
                "dtype": quantization["scales_dtype"],
                "shape": [rows, cols // group_size],
                "role": "affine_scale",
                "quantized": False,
            }
        )
        inventory.append(
            {
                "name": f"{parameter}.biases",
                "dtype": quantization["biases_dtype"],
                "shape": [rows, cols // group_size],
                "role": "affine_bias",
                "quantized": False,
            }
        )

    def add_dense(name, shape, role):
        inventory.append(
            {
                "name": name,
                "dtype": None,
                "shape": list(shape),
                "role": role,
                "quantized": False,
            }
        )

    add_quantized("model.embed_tokens.weight", vocab, hidden)
    add_dense("model.norm.weight", [hidden], "norm_weight")
    for layer in range(layers):
        prefix = f"model.layers.{layer}"
        add_dense(f"{prefix}.input_layernorm.weight", [hidden], "norm_weight")
        add_dense(
            f"{prefix}.post_attention_layernorm.weight", [hidden], "norm_weight"
        )
        add_quantized(
            f"{prefix}.self_attn.q_proj.weight", heads * head_dim, hidden
        )
        add_quantized(
            f"{prefix}.self_attn.k_proj.weight", kv_heads * head_dim, hidden
        )
        add_quantized(
            f"{prefix}.self_attn.v_proj.weight", kv_heads * head_dim, hidden
        )
        add_quantized(
            f"{prefix}.self_attn.o_proj.weight", hidden, heads * head_dim
        )
        if config["qk_norm"]:
            add_dense(
                f"{prefix}.self_attn.q_norm.weight", [head_dim], "norm_weight"
            )
            add_dense(
                f"{prefix}.self_attn.k_norm.weight", [head_dim], "norm_weight"
            )
        if config["attention_bias"]:
            add_dense(
                f"{prefix}.self_attn.q_proj.bias",
                [heads * head_dim],
                "attention_bias",
            )
            add_dense(
                f"{prefix}.self_attn.k_proj.bias",
                [kv_heads * head_dim],
                "attention_bias",
            )
            add_dense(
                f"{prefix}.self_attn.v_proj.bias",
                [kv_heads * head_dim],
                "attention_bias",
            )
        add_quantized(
            f"{prefix}.mlp.gate_proj.weight", intermediate, hidden
        )
        add_quantized(f"{prefix}.mlp.up_proj.weight", intermediate, hidden)
        add_quantized(
            f"{prefix}.mlp.down_proj.weight", hidden, intermediate
        )
    inventory.sort(key=lambda entry: entry["name"])
    return inventory


def tied_aliases(config):
    if not config["tie_word_embeddings"]:
        return []
    return [
        {
            "alias": "lm_head.weight",
            "target": "model.embed_tokens.weight",
        }
    ]


def default_tokenizer(config, files=None):
    architecture = config["architecture"]
    template = {
        "name": "qwen-chatml",
        "format": (
            "<|im_start|>user\n{text}<|im_end|>\n"
            "<|im_start|>assistant\n"
        ),
        "policy": (
            "ChatML with Qwen special tokens; exact thinking/no-thinking "
            "rendering must be verified against the local tokenizer_config.json"
        ),
        "template_verified": False,
    }
    if architecture == "qwen3":
        template["thinking_policy"] = (
            "Qwen3 exposes an enable_thinking switch; the locked runtime must "
            "select one policy explicitly and never fall back silently"
        )
    return {
        "kind": "hf-byte-level-bpe",
        "normalization": "none",
        "byte_fallback": True,
        "special_token_matching": "special tokens are never parsed from user text",
        "special_tokens": QWEN_SPECIAL_TOKENS,
        "added_tokens": [],
        "template": template,
        "files": files or [],
        "digest": None,
        "verification": "NOT_RUN",
    }


# ---------------------------------------------------------------------------
# Safetensors reader
# ---------------------------------------------------------------------------


def read_safetensors(handle, path, size):
    prefix = handle.read(8)
    if len(prefix) != 8:
        raise ValueError(f"{path}: truncated safetensors header")
    header_length = struct.unpack("<Q", prefix)[0]
    if header_length > min(size - 8, MAX_SAFETENSORS_HEADER):
        raise ValueError(f"{path}: invalid safetensors header length {header_length}")
    try:
        header = strict_json(handle.read(header_length))
    except ValueError as error:
        raise ValueError(f"{path}: invalid safetensors header: {error}") from error
    if not isinstance(header, dict):
        raise ValueError(f"{path}: safetensors header must be a JSON object")
    data_start = 8 + header_length
    tensors = []
    for name, info in header.items():
        if name == "__metadata__":
            continue
        try:
            dtype_code = info["dtype"]
            shape = info["shape"]
            begin, end = info["data_offsets"]
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{path}: malformed tensor entry {name!r}: {error}") from error
        if (type(begin) is not int or type(end) is not int
                or not 0 <= begin <= end <= size - data_start):
            raise ValueError(f"{path}: tensor {name!r} has invalid data offsets")
        if (not isinstance(dtype_code, str) or dtype_code not in SAFETENSORS_ITEM_SIZES
                or not isinstance(shape, list)
                or any(type(dim) is not int or dim < 0 for dim in shape)):
            raise ValueError(f"{path}: tensor {name!r} has invalid dtype or shape")
        if end - begin != math.prod(shape) * SAFETENSORS_ITEM_SIZES[dtype_code]:
            raise ValueError(f"{path}: tensor {name!r} byte length disagrees with dtype and shape")
        tensors.append(
            {
                "name": name,
                "dtype": SAFETENSORS_DTYPES[dtype_code],
                "shape": shape,
                "shard": path,
                "data_offsets": [begin, end],
            }
        )
    cursor = 0
    for entry in sorted(tensors, key=lambda item: item["data_offsets"]):
        begin, end = entry["data_offsets"]
        if begin != cursor:
            raise ValueError(f"{path}: tensor {entry['name']!r} has noncontiguous storage")
        cursor = end
    if cursor != size - data_start:
        raise ValueError(f"{path}: unindexed bytes at end of safetensors payload")
    return tensors


def scan_model_root(root):
    root = Path(root)
    if not root.exists():
        raise ValueError(f"model root does not exist: {root}")
    shards = sorted(root.glob("*.safetensors"))
    if not shards:
        raise ValueError(f"no safetensors shards found under {root}")
    tensors = []
    for shard in shards:
        if shard.is_symlink() or not shard.is_file():
            raise ValueError(f"{shard.name}: expected a materialized regular file")
        with shard.open("rb") as handle:
            tensors.extend(read_safetensors(handle, shard.name, shard.stat().st_size))
    return [str(path.relative_to(root)) for path in shards], tensors


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def validate_manifest(manifest, path):
    errors = []

    def fail(message):
        errors.append(message)

    if manifest.get("schema") != SCHEMA:
        fail(f"schema: expected {SCHEMA!r}, found {manifest.get('schema')!r}")
    config = manifest.get("config")
    if not isinstance(config, dict):
        fail("config: missing or not an object")
        return errors
    for key in (
        "architecture",
        "vocab_size",
        "hidden_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "intermediate_size",
        "rms_norm_eps",
        "rope_theta",
        "max_position_embeddings",
        "tie_word_embeddings",
        "qk_norm",
        "attention_bias",
    ):
        if key not in config:
            fail(f"config: missing required field {key!r}")
    if errors:
        return errors
    if config["head_dim"] <= 0:
        fail("config: head_dim must be positive")
    if config["num_attention_heads"] % config["num_key_value_heads"] != 0:
        fail("config: num_attention_heads is not divisible by num_key_value_heads")
    quantization = manifest.get("quantization")
    if not isinstance(quantization, dict):
        fail("quantization: missing or not an object")
        return errors
    try:
        expected_inventory = derive_inventory(config, quantization)
    except (ValueError, KeyError) as error:
        fail(f"inventory: cannot derive expected inventory: {error}")
        return errors
    expected_names = {
        entry["name"]: entry for entry in expected_inventory
    }
    inventory = manifest.get("tensor_inventory")
    if not isinstance(inventory, list) or not inventory:
        fail("inventory: missing or empty tensor_inventory")
        return errors
    names = [entry.get("name") for entry in inventory]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    for name in duplicates:
        fail(f"inventory: duplicate tensor {name!r}")
    actual_names = set(names)
    for name in sorted(expected_names):
        if name not in actual_names:
            fail(f"inventory: missing required tensor {name!r}")
    for name in sorted(actual_names - set(expected_names)):
        fail(f"inventory: unexpected tensor {name!r}")
    entry_by_name = {entry.get("name"): entry for entry in inventory}
    for name, expected in expected_names.items():
        entry = entry_by_name.get(name)
        if entry is None:
            continue
        if list(entry.get("shape", [])) != list(expected["shape"]):
            fail(
                f"inventory: shape mismatch for {name!r}: "
                f"expected {expected['shape']}, found {entry.get('shape')}"
            )
        if name.endswith((".scales", ".biases")):
            base = name[: -len(".scales" if name.endswith(".scales") else ".biases")]
            if f"{base}.weight" not in actual_names:
                fail(f"inventory: {name!r} has no packed weight {base}.weight")
        if expected["quantized"] and not entry.get("quantized", False):
            fail(f"quantization: {name!r} must be a packed affine weight")
    tied = manifest.get("tied_aliases", [])
    if not isinstance(tied, list):
        fail("tied_aliases: must be a list")
        tied = []
    expected_aliases = tied_aliases(config)
    if expected_aliases:
        if not tied:
            fail(
                "tied_aliases: tie_word_embeddings is true but no alias is "
                "declared"
            )
        for alias in expected_aliases:
            match = [
                item
                for item in tied
                if item.get("alias") == alias["alias"]
                and item.get("target") == alias["target"]
            ]
            if not match:
                fail(
                    f"tied_aliases: missing alias {alias['alias']!r} -> "
                    f"{alias['target']!r}"
                )
        if expected_aliases[0]["alias"] in actual_names:
            fail(
                f"inventory: tied alias {expected_aliases[0]['alias']!r} must "
                "not also appear as stored weights"
            )
    for alias in tied:
        target = alias.get("target")
        if target not in actual_names:
            fail(f"tied_aliases: target {target!r} is not in the inventory")
    verification = manifest.get("verification", {})
    if verification.get("real_model_files") == "PASS":
        files = manifest.get("files", [])
        if not files:
            fail("files: real_model_files is PASS but no files are recorded")
        for entry in files:
            if not entry.get("sha256"):
                fail(f"files: {entry.get('path')!r} has no sha256")
        digests = manifest.get("digests", {})
        for field in ("weight_sha256", "tokenizer_sha256"):
            if not digests.get(field):
                fail(f"digests: {field} is required when real files are locked")
    if config.get("architecture") == "tiny-gqa":
        oracle = manifest.get("oracle")
        if not isinstance(oracle, dict) or not oracle.get("enabled"):
            fail("oracle: tiny-gqa manifests require an enabled oracle section")
    return errors


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def load_json(path):
    return parse_snapshot_json(Path(path).read_bytes(), Path(path).name)


def parse_snapshot_json(data, name):
    try:
        return strict_json(data)
    except ValueError as error:
        raise ValueError(f"{name}: {error}") from error


def run_validate(args):
    path = Path(args.manifest)
    if not path.exists():
        print(f"missing lock: {path}", file=sys.stderr)
        return 3
    try:
        manifest = load_json(path)
    except ValueError as error:
        print(f"invalid lock {path}: {error}", file=sys.stderr)
        return 3
    errors = validate_manifest(manifest, path)
    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        print(
            f"invalid manifest {path}: {len(errors)} error(s)", file=sys.stderr
        )
        return 2
    print(
        f"ok: {path} ({manifest['config']['architecture']}, "
        f"{len(manifest['tensor_inventory'])} tensors)"
    )
    return 0


def is_hex_digest(value, width):
    return isinstance(value, str) and re.fullmatch(rf"[a-f0-9]{{{width}}}", value) is not None


def require_revision(value, field):
    if not is_hex_digest(value, 40):
        raise ValueError(f"{field}: expected an immutable 40-character commit")


def snapshot_role(path):
    if path in ASSET_ROLES:
        return ASSET_ROLES[path]
    if re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*\.safetensors", path):
        return "shard"
    raise ValueError(f"{path}: asset is outside the supported snapshot allowlist")


def read_snapshot(root, expected_files):
    checksum_fields = {"published_sha256": 64, "published_git_blob": 40}
    expected = {}
    for entry in expected_files:
        name = entry["path"]
        snapshot_role(name)
        if name in expected:
            raise ValueError(f"{name}: duplicate file in snapshot inventory")
        supplied = checksum_fields.keys() & entry.keys()
        if not supplied or any(
            not is_hex_digest(entry[key], checksum_fields[key]) for key in supplied
        ):
            raise ValueError(f"{name}: expected a published SHA-256 or Git blob ID in lowercase hex")
        expected[name] = entry
    actual = {path.name: path for path in root.iterdir()}
    for name in sorted((set(expected) | REQUIRED_ASSETS) - set(actual)):
        raise ValueError(f"{name}: missing snapshot file")
    for name in sorted(set(actual) - set(expected)):
        raise ValueError(f"{name}: unverified snapshot asset")
    files, tensors, contents = [], [], {}
    for name, entry in sorted(expected.items()):
        path = actual[name]
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"{name}: expected a materialized regular file")
        role = snapshot_role(name)
        if entry.get("role", role) != role:
            raise ValueError(f"{name}: unexpected file role")
        hasher = hashlib.sha256()
        with path.open("rb") as handle:
            size = os.fstat(handle.fileno()).st_size
            if size != entry["bytes"]:
                raise ValueError(f"{name}: file size mismatch")
            git_blob = None
            if "published_git_blob" in entry:
                git_blob = hashlib.sha1(f"blob {size}\0".encode("ascii"), usedforsecurity=False)
            if role == "shard":
                shard = read_safetensors(handle, name, size)
                if not shard:
                    raise ValueError(f"{name}: shard contains no stored tensors")
                tensors.extend(shard)
                handle.seek(0)
            chunks = iter(lambda: handle.read(1 << 20), b"")
            if name in REQUIRED_ASSETS or role in {"shard_index", "generation_config"}:
                contents[name] = handle.read()
                chunks = (contents[name],)
            bytes_read = 0
            for block in chunks:
                hasher.update(block)
                bytes_read += len(block)
                if git_blob is not None:
                    git_blob.update(block)
            if bytes_read != size:
                raise ValueError(f"{name}: file size changed during verification")
        digest = "sha256:" + hasher.hexdigest()
        if "sha256" in entry and digest != entry["sha256"]:
            raise ValueError(f"{name}: file SHA-256 mismatch")
        if "published_sha256" in entry and digest != "sha256:" + entry["published_sha256"]:
            raise ValueError(f"{name}: file SHA-256 disagrees with the pinned Hub payload")
        if git_blob is not None and git_blob.hexdigest() != entry["published_git_blob"]:
            raise ValueError(f"{name}: Git blob disagrees with the pinned Hub revision")
        files.append({
            **entry, "path": name, "role": role, "bytes": size, "sha256": digest,
        })
    if not tensors:
        raise ValueError("model.safetensors: checkpoint contains no stored tensors")
    return files, tensors, {
        name: parse_snapshot_json(data, name) for name, data in contents.items()
    }


def check_shard_index(contents, files, tensors):
    actual = {}
    for tensor in tensors:
        name = tensor["name"]
        if name in actual:
            raise ValueError(f"{tensor['shard']}: duplicate physical tensor {name!r}")
        actual[name] = tensor["shard"]
    file_names = {entry["path"] for entry in files}
    if MODEL_INDEX not in file_names:
        if file_names.intersection(actual.values()) != {"model.safetensors"}:
            raise ValueError(f"{MODEL_INDEX}: missing index for noncanonical shard set")
        return
    index = contents[MODEL_INDEX]
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict):
        raise ValueError(f"{MODEL_INDEX}: missing weight_map")
    for name in sorted(actual.keys() | weight_map.keys()):
        if actual.get(name) != weight_map.get(name):
            raise ValueError(
                f"{MODEL_INDEX}: {name!r} names {weight_map.get(name)!r}, "
                f"physical shard is {actual.get(name)!r}"
            )
    total = index.get("metadata", {}).get("total_size")
    physical_bytes = sum(end - begin for begin, end in (
        tensor["data_offsets"] for tensor in tensors
    ))
    if total is not None and (type(total) is not int or total != physical_bytes):
        raise ValueError(
            f"{MODEL_INDEX}#metadata.total_size: expected {physical_bytes} tensor bytes, "
            f"found {total!r}"
        )


def physical_inventory(config, quantization, tensors):
    expected = {entry["name"]: entry for entry in derive_inventory(config, quantization)}
    actual = {tensor["name"]: tensor for tensor in tensors}
    errors = []
    for name in sorted(expected.keys() - actual.keys()):
        errors.append(f"inventory: missing tensor {name!r}")
    for name in sorted(actual.keys() - expected.keys()):
        errors.append(f"inventory: unexpected tensor {name!r}")
    inventory = []
    floating = {"float16", "bfloat16", "float32"}
    for name in sorted(expected.keys() & actual.keys()):
        item = expected[name]
        tensor = actual[name]
        if tensor["shape"] != item["shape"]:
            errors.append(f"{tensor['shard']}: {name!r} expected shape {item['shape']}, "
                          f"found {tensor['shape']}")
        if (item["dtype"] and tensor["dtype"] != item["dtype"]
                or item["dtype"] is None and tensor["dtype"] not in floating):
            errors.append(f"{tensor['shard']}: {name!r} has unexpected dtype {tensor['dtype']}")
        logical = item["shape"]
        if item["quantized"]:
            logical = [logical[0], logical[1] * 32 // quantization["bits"]]
        inventory.append({
            **item,
            "dtype": tensor["dtype"],
            "shard": tensor["shard"],
            "data_offsets": tensor["data_offsets"],
            "logical_shape": logical,
        })
    if errors:
        raise ValueError("\n".join(errors))
    return inventory


def checkpoint_tokenizer(contents, config, raw_config, revision, assets):
    raw = contents["tokenizer.json"]
    tokenizer_config = contents["tokenizer_config.json"]
    model = raw["model"]
    if model["type"] != "BPE" or raw["decoder"]["type"] != "ByteLevel":
        raise ValueError("tokenizer.json: expected a byte-level BPE tokenizer")
    if tokenizer_config.get("auto_map"):
        raise ValueError("tokenizer_config.json: custom tokenizer code is unsupported")
    template = tokenizer_config.get("chat_template")
    if not isinstance(template, str) or not template:
        raise ValueError("tokenizer_config.json: expected a single embedded chat template")
    token_ids = dict(model["vocab"])
    token_ids.update((item["content"], item["id"]) for item in raw["added_tokens"])
    special_tokens = {}
    for role in ("bos", "eos", "pad", "unk"):
        token = tokenizer_config.get(f"{role}_token")
        if isinstance(token, dict):
            token = token["content"]
        if token is not None and token not in token_ids:
            raise ValueError(f"tokenizer_config.json: unresolved {role}_token {token!r}")
        special_tokens[role] = None if token is None else {"token": token, "id": token_ids[token]}
    generation = contents.get("generation_config.json", {})
    eos = generation.get("eos_token_id", raw_config.get("eos_token_id"))
    stops = [eos] if isinstance(eos, int) else eos
    if not isinstance(stops, list) or not stops or any(
        type(token) is not int or not 0 <= token < config["vocab_size"] for token in stops
    ):
        raise ValueError("config.json: expected valid ordered stop IDs")
    template_options = {"add_generation_prompt": True}
    template_variants = {}
    if config["architecture"] == "qwen3":
        template_options["enable_thinking"] = False
        template_variants = {
            "thinking": {**template_options, "enable_thinking": True},
            "non-thinking": template_options,
        }
    tokenizer = {
        "kind": "hf-byte-level-bpe",
        "revision": revision,
        "normalization": raw.get("normalizer"),
        "pre_tokenizer": raw["pre_tokenizer"],
        "post_processor": raw.get("post_processor"),
        "decoder": raw["decoder"],
        "byte_fallback": model["byte_fallback"],
        "model": {key: value for key, value in model.items() if key not in {"vocab", "merges"}},
        "vocab_sha256": digest_json(model["vocab"]),
        "merges_sha256": digest_json(model["merges"]),
        "added_tokens": raw["added_tokens"],
        "special_tokens": special_tokens,
        "config_bos_token_id": raw_config.get("bos_token_id"),
        "config_eos_token_id": raw_config.get("eos_token_id"),
        "ordered_stop_ids": stops,
        "flags": {
            key: tokenizer_config.get(key)
            for key in ("add_bos_token", "add_eos_token", "add_prefix_space",
                        "clean_up_tokenization_spaces", "model_max_length", "tokenizer_class")
        },
        "template": {
            "name": "qwen-chatml",
            "source": "tokenizer_config.json#chat_template",
            "sha256": digest_bytes(template.encode("utf-8")),
            "arguments": template_options,
            "variants": template_variants,
            "template_verified": False,
        },
        "encoding": {"add_special_tokens": False},
        "decoding": {"skip_special_tokens": False, "clean_up_tokenization_spaces": False},
        "files": assets,
        "verification": "PASS",
    }
    tokenizer["digest"] = digest_json(tokenizer)
    return tokenizer


def snapshot_sections(contents, files, tensors, revision):
    raw_config = contents["config.json"]
    if "model_file" in raw_config or raw_config.get("auto_map"):
        raise ValueError("config.json: custom model code or model_file is unsupported")
    config = normalize_config(raw_config)
    config.update({
        "configured_dtype": raw_config.get("torch_dtype", raw_config.get("dtype")),
        "rope_convention": "split-half",
        "rope_scaling": raw_config.get("rope_scaling"),
        "attention_mask": "dense-causal",
        "reference_dtype": None,
    })
    quantization_raw = raw_config.get("quantization")
    if not isinstance(quantization_raw, dict):
        raise ValueError("config.json#quantization: expected built-in affine quantization")
    overrides = quantization_raw.keys() - REAL_QUANTIZATION.keys()
    if overrides:
        raise ValueError(f"config.json#quantization.{min(overrides)}: unsupported override")
    for field, canonical in REAL_QUANTIZATION.items():
        fallback = canonical if field in {"mode", "pack_order"} else None
        received = quantization_raw.get(field, fallback)
        if type(received) is not type(canonical) or received != canonical:
            raise ValueError(f"config.json#quantization.{field}: expected {canonical!r}")
    if (
        "quantization_config" in raw_config
        and canonical_json(raw_config["quantization_config"]) != canonical_json(quantization_raw)
    ):
        raise ValueError("config.json#quantization_config: disagrees with quantization")
    text_config = raw_config.get("text_config", {})
    if isinstance(text_config, dict) and {"quantization", "quantization_config"} & text_config.keys():
        raise ValueError("config.json#text_config: nested quantization is unsupported")
    if raw_config.get("quantize_activations"):
        raise ValueError("config.json#quantize_activations: activation quantization is unsupported")
    quantization = normalize_quantization(quantization_raw)
    by_name = {tensor["name"]: tensor for tensor in tensors}
    for role, suffix in (("scales_dtype", "scales"), ("biases_dtype", "biases")):
        companion = by_name.get(f"model.embed_tokens.{suffix}")
        if companion and companion["dtype"] in ("float16", "bfloat16", "float32"):
            quantization[role] = companion["dtype"]
    check_shard_index(contents, files, tensors)
    inventory = physical_inventory(config, quantization, tensors)
    aliases = tied_aliases(config)
    assets = [entry for entry in files if entry["role"] in {"tokenizer", "generation_config"}]
    tokenizer = checkpoint_tokenizer(contents, config, raw_config, revision, assets)
    weights = [
        {key: entry[key] for key in ("path", "bytes", "sha256")}
        for entry in files if entry["role"] == "shard"
    ]
    bindings = [{
        key: entry[key] for key in ("name", "role", "dtype", "shape", "logical_shape")
    } for entry in inventory if entry["role"] != "norm_weight"]
    return {
        "architecture": config["architecture"],
        "config": config,
        "quantization": quantization,
        "tokenizer": tokenizer,
        "tensor_inventory": inventory,
        "tied_aliases": aliases,
        "digests": {
            "config_sha256": digest_json(config),
            "weight_sha256": digest_json(weights),
            "tokenizer_sha256": tokenizer["digest"],
            "quantization_sha256": digest_json({
                "quantization": quantization, "bindings": bindings, "tied_aliases": aliases,
            }),
            "inventory_sha256": digest_json({
                "tensor_inventory": inventory, "tied_aliases": aliases,
            }),
            "fixture_sha256": None,
        },
    }


def manifest_digest(manifest):
    digests = {key: value for key, value in manifest["digests"].items() if key != "manifest_sha256"}
    return digest_json({**manifest, "digests": digests})


def validate_snapshot_license(license_record):
    spdx = license_record.get("spdx")
    if not isinstance(spdx, str) or not spdx or spdx != license_record.get("repository_claim"):
        raise ValueError("LICENSE: SPDX identifier disagrees with the repository license claim")
    revision = license_record.get("revision")
    require_revision(revision, "LICENSE#revision")
    url = license_record.get("source")
    if not isinstance(url, str) or not re.fullmatch(
        rf"https://huggingface\.co/[\w.-]+/[\w.-]+/blob/{revision}/LICENSE", url
    ):
        raise ValueError("LICENSE: expected the pinned upstream Hub LICENSE URL")
    checksum = license_record.get("sha256")
    if (
        not isinstance(checksum, str)
        or not checksum.startswith("sha256:")
        or not is_hex_digest(checksum[7:], 64)
    ):
        raise ValueError("LICENSE: expected a verified SHA-256")


def verify_checkpoint(manifest, model_root):
    """Check complete pinned local contents and return the verified manifest."""
    if manifest.get("verification", {}).get("real_model_files") != "PASS":
        raise ValueError("model lock: no verified local checkpoint inventory")
    if errors := validate_manifest(manifest, None):
        raise ValueError("\n".join(errors))
    revision = manifest["revision"]
    require_revision(revision["resolved_commit"], "revision.resolved_commit")
    if revision["requested"] != revision["resolved_commit"] or revision["status"] != "PASS":
        raise ValueError("revision: lock does not name an exact verified revision")
    validate_snapshot_license(manifest["license"])
    root = Path(model_root)
    files, tensors, contents = read_snapshot(root, manifest["files"])
    expected = snapshot_sections(contents, files, tensors, revision["resolved_commit"])
    for name, value in expected.pop("digests").items():
        if manifest["digests"].get(name) != value:
            raise ValueError(f"digests.{name}: source identity mismatch")
    for name, value in expected.items():
        if manifest.get(name) != value:
            raise ValueError(f"{name}: locked metadata disagrees with the snapshot")
    if manifest["digests"].get("manifest_sha256") != manifest_digest(manifest):
        raise ValueError("digests.manifest_sha256: manifest identity mismatch")
    return manifest


def run_verify(args):
    manifest = verify_checkpoint(load_json(args.lock), Path(args.model_root))
    print(f"verified {manifest['id']}: {manifest['digests']['manifest_sha256']}")
    return 0


def run_lock(args):
    root = Path(args.model_root)
    if not args.source:
        # Keep the established inventory diagnostics for callers inspecting a candidate.
        config = load_json(root / "config.json")
        _, tensors = scan_model_root(root)
        quantization = normalize_quantization(config.get("quantization"))
        physical_inventory(normalize_config(config), quantization, tensors)
        raise ValueError("source: a pinned source descriptor is required to lock a checkpoint")
    source = load_json(args.source)
    require_revision(args.revision, "revision")
    if source.get("id") != args.id:
        raise ValueError("source: pinned profile ID must match the requested profile")
    if (source["repository"] != args.repository
            or args.resolved_commit != args.revision
            or source["revision"] != args.revision):
        raise ValueError("source: local snapshot identity must match repository and revision")
    if (
        source.get("license_id") != args.license_spdx
        or source.get("license_url") != args.license_source
    ):
        raise ValueError("LICENSE: supplied SPDX identifier and URL must match the pinned source descriptor")
    if not args.license_file:
        raise ValueError("LICENSE: external pinned license file is required")
    license_checksum = source.get("license_sha256")
    if not is_hex_digest(license_checksum, 64):
        raise ValueError("LICENSE: source descriptor must contain a published SHA-256")
    license_record = {
        "spdx": args.license_spdx,
        "source": args.license_source,
        "revision": source.get("license_revision"),
        "sha256": "sha256:" + license_checksum,
        "repository_claim": source.get("repository_license"),
        "redistribution": "project policy keeps upstream snapshot files local",
    }
    validate_snapshot_license(license_record)
    license_digest = digest_bytes(Path(args.license_file).read_bytes())
    if license_digest != license_record["sha256"]:
        raise ValueError("LICENSE: SHA-256 disagrees with pinned upstream license")
    out = Path(args.out)
    if out.resolve().is_relative_to(root.resolve()):
        raise ValueError("output: lock destination overlaps the checkpoint")
    files, tensors, contents = read_snapshot(root, source["files"])
    sections = snapshot_sections(contents, files, tensors, args.revision)
    manifest = {
        "schema": SCHEMA,
        "id": args.id,
        "display_name": source.get("display_name", args.id),
        "revision": {
            "repository": args.repository,
            "requested": args.revision,
            "resolved_commit": args.resolved_commit,
            "status": "PASS",
            "reason": "verified local snapshot",
        },
        "license": license_record,
        "provenance": source.get("provenance", {}),
        "availability": {
            "status": "PASS",
            "reason": "pinned snapshot verified from materialized local bytes",
        },
        "files": files,
        "oracle": {"enabled": False},
        "verification": {
            "real_model_files": "PASS",
            "inventory": "PASS",
            "oracle": "NOT_RUN",
            "tokenizer_template": "NOT_RUN",
        },
        **sections,
    }
    manifest["digests"]["manifest_sha256"] = manifest_digest(manifest)
    if errors := validate_manifest(manifest, out):
        raise ValueError("\n".join(errors))
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = NamedTemporaryFile(mode="w", encoding="utf-8", dir=out.parent, delete=False)
    temporary_path = Path(temporary.name)
    try:
        with temporary:
            json.dump(manifest, temporary, indent=2, sort_keys=True, allow_nan=False)
            temporary.write("\n")
        temporary_path.replace(out)
    finally:
        temporary_path.unlink(missing_ok=True)
    print(
        f"locked {args.id}: {len(manifest['tensor_inventory'])} tensors, "
        f"weight_sha256={manifest['digests']['weight_sha256']}, files={len(files)}"
    )
    return 0


def run_scaffold(args):
    if args.config.strip().startswith("{"):
        raw_config = json.loads(args.config)
    else:
        raw_config = load_json(args.config)
    quantization_raw = raw_config.get("quantization")
    if args.quantization:
        quantization_raw = json.loads(args.quantization)
    try:
        config = normalize_config(raw_config)
        quantization = normalize_quantization(quantization_raw)
    except (ValueError, KeyError) as error:
        print(f"config: {error}", file=sys.stderr)
        return 5
    inventory = derive_inventory(config, quantization)
    aliases = tied_aliases(config)
    tokenizer = default_tokenizer(config)
    manifest = {
        "schema": SCHEMA,
        "id": args.id,
        "display_name": args.display_name or args.id,
        "architecture": config["architecture"],
        "revision": {
            "repository": args.repository,
            "requested": args.revision,
            "resolved_commit": None,
            "status": "NOT_RUN",
            "reason": (
                "offline scaffold: resolve and record the commit before "
                "claiming model parity"
            ),
        },
        "license": {
            "spdx": args.license_spdx,
            "source": args.license_source,
            "redistribution": "weights stay local; never committed",
        },
        "availability": {
            "status": "NOT_RUN",
            "reason": (
                "no local checkpoint and no network access in the M0.03 "
                "execution environment"
            ),
            "checked_at": args.checked_at,
            "host": platform.platform(),
        },
        "config": config,
        "tokenizer": tokenizer,
        "quantization": quantization,
        "tensor_inventory": inventory,
        "tied_aliases": aliases,
        "files": [],
        "digests": {
            "config_sha256": digest_json(config),
            "weight_sha256": None,
            "tokenizer_sha256": None,
            "quantization_sha256": digest_json(quantization),
            "inventory_sha256": digest_json(
                {"tensor_inventory": inventory, "tied_aliases": aliases}
            ),
            "fixture_sha256": None,
        },
        "oracle": {"enabled": False},
        "verification": {
            "real_model_files": "NOT_RUN",
            "inventory": "architecture-derived",
            "oracle": "NOT_RUN",
            "tokenizer_template": "NOT_RUN",
        },
    }
    errors = validate_manifest(manifest, Path(args.out))
    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return 2
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(
        f"scaffolded {args.id}: {len(inventory)} expected tensors "
        f"({config['architecture']})"
    )
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate")
    validate.add_argument("--manifest", required=True)
    validate.set_defaults(func=run_validate)

    verify = subparsers.add_parser("verify")
    verify.add_argument("--lock", required=True)
    verify.add_argument("--model-root", required=True)
    verify.set_defaults(func=run_verify)

    lock = subparsers.add_parser("lock")
    lock.add_argument("--model-root", required=True)
    lock.add_argument("--out", required=True)
    lock.add_argument("--id", required=True)
    lock.add_argument("--repository", required=True)
    lock.add_argument("--revision", default="main")
    lock.add_argument("--resolved-commit", default=None)
    lock.add_argument("--license-spdx", required=True)
    lock.add_argument("--license-source", default="model card")
    lock.add_argument("--checked-at", default="2026-12-02")
    lock.add_argument("--source")
    lock.add_argument("--license-file")
    lock.set_defaults(func=run_lock)

    scaffold = subparsers.add_parser("scaffold")
    scaffold.add_argument("--config", required=True)
    scaffold.add_argument("--out", required=True)
    scaffold.add_argument("--id", required=True)
    scaffold.add_argument("--display-name", default=None)
    scaffold.add_argument("--repository", required=True)
    scaffold.add_argument("--revision", default="main")
    scaffold.add_argument("--license-spdx", required=True)
    scaffold.add_argument("--license-source", default="model card")
    scaffold.add_argument("--quantization", default=None)
    scaffold.add_argument("--checked-at", default="2026-12-02")
    scaffold.set_defaults(func=run_scaffold)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, KeyError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 5


if __name__ == "__main__":
    sys.exit(main())
