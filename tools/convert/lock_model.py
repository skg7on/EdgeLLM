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
import platform
import struct
import sys
from pathlib import Path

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
QWEN_SPECIAL_TOKENS = {
    "eos": {"token": "<|im_end|>", "id": 151645},
    "pad": {"token": "<|endoftext|>", "id": 151643},
    "im_start": {"token": "<|im_start|>", "id": 151644},
}
QWEN_TOKENIZER_FILES = [
    "config.json",
    "generation_config.json",
    "merges.txt",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
]


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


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
        while True:
            block = handle.read(1 << 20)
            if not block:
                break
            hasher.update(block)
            size += len(block)
    return "sha256:" + hasher.hexdigest(), size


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


def read_safetensors(path):
    size = path.stat().st_size
    with open(path, "rb") as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise ValueError(f"{path}: truncated safetensors header")
        header_length = struct.unpack("<Q", prefix)[0]
        if header_length > size - 8:
            raise ValueError(f"{path}: header length exceeds file size")
        header = json.loads(handle.read(header_length))
    data_start = 8 + header_length
    tensors = []
    for name, info in header.items():
        if name == "__metadata__":
            continue
        try:
            dtype_code = info["dtype"]
            shape = list(info["shape"])
            begin, end = info["data_offsets"]
        except (KeyError, TypeError) as error:
            raise ValueError(f"{path}: malformed tensor entry {name!r}: {error}")
        if not (0 <= begin <= end <= size - data_start):
            raise ValueError(f"{path}: tensor {name!r} has invalid data offsets")
        tensors.append(
            {
                "name": name,
                "dtype": SAFETENSORS_DTYPES.get(dtype_code, dtype_code.lower()),
                "shape": shape,
                "file": str(path),
                "data_offsets": [begin, end],
                "absolute_offsets": [data_start + begin, data_start + end],
            }
        )
    return tensors


def scan_model_root(root):
    root = Path(root)
    if not root.exists():
        raise ValueError(f"model root does not exist: {root}")
    shards = sorted(root.rglob("*.safetensors"))
    if not shards:
        raise ValueError(f"no safetensors shards found under {root}")
    tensors = []
    for shard in shards:
        tensors.extend(read_safetensors(shard))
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
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def run_validate(args):
    path = Path(args.manifest)
    if not path.exists():
        print(f"missing lock: {path}", file=sys.stderr)
        return 3
    try:
        manifest = load_json(path)
    except json.JSONDecodeError as error:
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


def run_lock(args):
    root = Path(args.model_root)
    config_path = root / "config.json"
    if not config_path.exists():
        print(f"missing config: {config_path}", file=sys.stderr)
        return 3
    raw_config = load_json(config_path)
    try:
        config = normalize_config(raw_config)
        quantization = normalize_quantization(raw_config.get("quantization"))
    except ValueError as error:
        print(f"config: {error}", file=sys.stderr)
        return 5
    expected_inventory = derive_inventory(config, quantization)
    expected_names = {entry["name"] for entry in expected_inventory}
    aliases = tied_aliases(config)
    alias_names = {item["alias"] for item in aliases}

    try:
        shard_paths, tensors = scan_model_root(root)
    except ValueError as error:
        print(f"model: {error}", file=sys.stderr)
        return 5
    tensors = [tensor for tensor in tensors if tensor["name"] not in alias_names]
    actual_names = {tensor["name"] for tensor in tensors}
    errors = []
    for name in sorted(expected_names - actual_names):
        errors.append(f"inventory: missing tensor {name!r}")
    for name in sorted(actual_names - expected_names):
        errors.append(f"inventory: unexpected tensor {name!r}")
    by_name = {tensor["name"]: tensor for tensor in tensors}
    for expected in expected_inventory:
        actual = by_name.get(expected["name"])
        if actual is None:
            continue
        if actual["shape"] != expected["shape"]:
            errors.append(
                f"inventory: shape mismatch for {expected['name']!r}: "
                f"expected {expected['shape']}, found {actual['shape']}"
            )
        if expected["quantized"] and actual["dtype"] != quantization["word_dtype"]:
            errors.append(
                f"quantization: {expected['name']!r} expected "
                f"{quantization['word_dtype']} packed words, found "
                f"{actual['dtype']}"
            )
    if aliases:
        embed = by_name.get("model.embed_tokens.weight")
        lm_head = by_name.get("lm_head.weight")
        if lm_head is not None and embed is not None:
            if lm_head["shape"] != embed["shape"]:
                errors.append(
                    "tied_aliases: lm_head.weight shape differs from "
                    "model.embed_tokens.weight"
                )
    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        print(
            f"invalid checkpoint {root}: {len(errors)} inventory error(s)",
            file=sys.stderr,
        )
        return 2

    files = []
    for relative in shard_paths:
        digest, size = digest_file(root / relative)
        files.append(
            {"path": relative, "sha256": digest, "bytes": size, "role": "shard"}
        )
    tokenizer_files = []
    for name in QWEN_TOKENIZER_FILES:
        candidate = root / name
        if candidate.exists():
            digest, size = digest_file(candidate)
            tokenizer_files.append(
                {
                    "path": name,
                    "sha256": digest,
                    "bytes": size,
                    "role": "tokenizer",
                }
            )
    for entry in tokenizer_files:
        files.append(entry)

    weight_hasher = hashlib.sha256()
    for tensor in sorted(tensors, key=lambda item: item["name"]):
        weight_hasher.update(tensor["name"].encode("utf-8"))
        weight_hasher.update(b"\0")
        weight_hasher.update(tensor["dtype"].encode("utf-8"))
        weight_hasher.update(b"\0")
        weight_hasher.update(canonical_json(tensor["shape"]).encode("utf-8"))
        weight_hasher.update(b"\0")
        with open(tensor["file"], "rb") as handle:
            handle.seek(tensor["absolute_offsets"][0])
            remaining = tensor["absolute_offsets"][1] - tensor["absolute_offsets"][0]
            while remaining:
                block = handle.read(min(1 << 20, remaining))
                if not block:
                    raise ValueError(
                        f"{tensor['file']}: truncated tensor {tensor['name']!r}"
                    )
                weight_hasher.update(block)
                remaining -= len(block)
    weight_digest = "sha256:" + weight_hasher.hexdigest()

    tokenizer_hasher = hashlib.sha256()
    for entry in tokenizer_files:
        tokenizer_hasher.update(entry["path"].encode("utf-8"))
        tokenizer_hasher.update(b"\0")
        with open(root / entry["path"], "rb") as handle:
            while True:
                block = handle.read(1 << 20)
                if not block:
                    break
                tokenizer_hasher.update(block)
    tokenizer_digest = "sha256:" + tokenizer_hasher.hexdigest()

    inventory = [
        {
            "name": tensor["name"],
            "dtype": tensor["dtype"],
            "shape": tensor["shape"],
            "role": "stored",
            "quantized": tensor["dtype"] == quantization["word_dtype"],
        }
        for tensor in sorted(tensors, key=lambda item: item["name"])
    ]
    tokenizer = default_tokenizer(config, tokenizer_files)
    tokenizer["digest"] = tokenizer_digest
    tokenizer["verification"] = "PASS" if tokenizer_files else "NOT_RUN"
    manifest = {
        "schema": SCHEMA,
        "id": args.id,
        "display_name": args.id,
        "architecture": config["architecture"],
        "revision": {
            "repository": args.repository,
            "requested": args.revision,
            "resolved_commit": args.resolved_commit,
            "status": "PASS",
            "reason": "locked from a local checkpoint",
        },
        "license": {
            "spdx": args.license_spdx,
            "source": args.license_source,
            "redistribution": "weights stay local; never committed",
        },
        "availability": {
            "status": "PASS",
            "reason": f"local checkpoint locked from {root}",
            "checked_at": args.checked_at,
            "host": platform.platform(),
        },
        "config": config,
        "tokenizer": tokenizer,
        "quantization": quantization,
        "tensor_inventory": inventory,
        "tied_aliases": aliases,
        "files": files,
        "digests": {
            "config_sha256": digest_json(config),
            "weight_sha256": weight_digest,
            "tokenizer_sha256": tokenizer_digest,
            "quantization_sha256": digest_json(quantization),
            "inventory_sha256": digest_json(
                {"tensor_inventory": inventory, "tied_aliases": aliases}
            ),
            "fixture_sha256": None,
        },
        "oracle": {"enabled": False},
        "verification": {
            "real_model_files": "PASS",
            "inventory": "PASS",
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
        f"locked {args.id}: {len(inventory)} tensors, "
        f"weight_sha256={weight_digest}, files={len(files)}"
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
    except (ValueError, KeyError, json.JSONDecodeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 5


if __name__ == "__main__":
    sys.exit(main())
