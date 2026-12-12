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

"""Generate the seeded tiny GQA fixture and its numerical oracle.

The tool is deliberately offline and dependency-free (standard library only).
It produces a small synthetic decoder with the same mathematical operators as
the target Qwen2.5/Qwen3 models: GQA attention, per-head Q/K RMSNorm, RoPE,
SwiGLU and a tied output projection. Weights are deterministically generated
from a seed, affine-quantized to 4 bits and packed in the MLX word layout.

Commands::

    export_fixture.py generate --out DIR [--seed N] [mutations]
    export_fixture.py verify --manifest LOCK --out DIR

``generate`` writes weights, tokenizer fixtures, oracle slices and a manifest.
``verify`` regenerates the locked configuration into an empty directory and
compares every deterministic digest, naming the first mismatch.
"""

import argparse
import hashlib
import json
import math
import platform
import struct
import sys
import unicodedata
from pathlib import Path

SCHEMA = "edgellm.model-manifest/1"
GENERATOR_VERSION = "m0.03.1"
DEFAULT_SEED = 20251202
DEFAULT_GROUP_SIZE = 32
DEFAULT_BITS = 4
DEFAULT_PACK_ORDER = "low-nibble-first"

BOS_ID = 256
EOS_ID = 257
PAD_ID = 258
USER_ID = 259

DTYPES = ("float32", "float16", "bfloat16")
REFERENCE_DTYPE = "float64"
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
PER_LAYER_STAGES = (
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
    "k_cache",
    "v_cache",
)
TOLERANCE_FLOORS = {
    "float32": (1e-5, 1e-5),
    "float16": (5e-3, 5e-3),
    "bfloat16": (5e-2, 5e-2),
}

DEFAULT_CONFIG = {
    "architecture": "tiny-gqa",
    "vocab_size": 260,
    "hidden_size": 32,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 8,
    "intermediate_size": 64,
    "rms_norm_eps": 1e-5,
    "rope_theta": 10000.0,
    "max_position_embeddings": 64,
    "tie_word_embeddings": True,
    "qk_norm": True,
    "attention_bias": False,
    "hidden_act": "silu",
    "norm_kind": "rmsnorm",
    "attention_kind": "gqa",
    "mlp_kind": "swiglu",
    "reference_dtype": "float32",
}

# Qwen3 fixture: split-half (non-interleaved) RoPE, per-head Q/K RMSNorm with
# nonidentity weights, and an attention width (heads * head_dim = 128) that
# differs from the hidden size (64) — the same shape relationship as the real
# Qwen3-4B (heads * head_dim = 4096 vs hidden = 2560).
QWEN3_CONFIG = {
    "architecture": "qwen3",
    "vocab_size": 260,
    "hidden_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 8,
    "num_key_value_heads": 4,
    "head_dim": 16,
    "intermediate_size": 128,
    "rms_norm_eps": 1e-5,
    "rope_theta": 10000.0,
    "max_position_embeddings": 64,
    "tie_word_embeddings": True,
    "qk_norm": True,
    "attention_bias": False,
    "hidden_act": "silu",
    "norm_kind": "rmsnorm",
    "attention_kind": "gqa",
    "mlp_kind": "swiglu",
    "reference_dtype": "float32",
    "rope_convention": "split-half",
}


# ---------------------------------------------------------------------------
# Deterministic primitives
# ---------------------------------------------------------------------------


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def sha256_text(text):
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def digest_json(value):
    return sha256_text(canonical_json(value))


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def f16(value):
    try:
        return struct.unpack("<e", struct.pack("<e", value))[0]
    except OverflowError:
        return math.copysign(math.inf, value)


def bf16(value):
    bits = struct.unpack("<I", struct.pack("<f", value))[0]
    lsb = (bits >> 16) & 1
    bits = (bits + 0x7FFF + lsb) & 0xFFFFFFFF
    return struct.unpack("<f", struct.pack("<I", (bits >> 16) << 16))[0]


def identity(value):
    return value


ROUNDERS = {
    "float64": identity,
    "float32": f32,
    "float16": f16,
    "bfloat16": bf16,
}


class SplitMix64:
    def __init__(self, seed):
        self.state = seed & 0xFFFFFFFFFFFFFFFF

    def next(self):
        self.state = (self.state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return z ^ (z >> 31)


def tensor_rng(seed, name):
    digest = hashlib.sha256(f"{seed}:{name}".encode("utf-8")).digest()
    return SplitMix64(int.from_bytes(digest[:8], "little"))


def generate_quantized_values(seed, name, count):
    rng = tensor_rng(seed, name)
    # Keep activations inside the FP16 range while retaining 255 distinct
    # levels for the affine quantizer.
    return [
        f32((((rng.next() >> 33) % 255) - 127) / 32.0) for _ in range(count)
    ]


def generate_norm_values(seed, name, count):
    rng = tensor_rng(seed, name)
    return [f32((32 + (rng.next() % 64)) / 64.0) for _ in range(count)]


# ---------------------------------------------------------------------------
# Affine quantization and packing
# ---------------------------------------------------------------------------


def quantize_row(row, group_size, bits):
    qmax = (1 << bits) - 1
    groups = len(row) // group_size
    quantized = []
    scales = []
    biases = []
    for group in range(groups):
        values = row[group * group_size : (group + 1) * group_size]
        low = min(values)
        high = max(values)
        if high == low:
            scale = 1.0
            bias = f32(low)
            group_q = [0] * group_size
        else:
            scale = f32((high - low) / qmax)
            bias = f32(low)
            group_q = []
            for value in values:
                q = int(round((value - bias) / scale))
                group_q.append(max(0, min(qmax, q)))
        quantized.extend(group_q)
        scales.append(scale)
        biases.append(bias)
    return quantized, scales, biases


def dequantize_row(quantized, scales, biases, group_size):
    out = []
    for index, q in enumerate(quantized):
        group = index // group_size
        out.append(f32(q * scales[group] + biases[group]))
    return out


def pack_row(quantized, bits, pack_order):
    values_per_word = 32 // bits
    if len(quantized) % values_per_word != 0:
        raise ValueError(
            f"row length {len(quantized)} is not divisible by {values_per_word}"
        )
    mask = (1 << bits) - 1
    words = []
    for start in range(0, len(quantized), values_per_word):
        chunk = quantized[start : start + values_per_word]
        word = 0
        for offset, q in enumerate(chunk):
            if pack_order == "low-nibble-first":
                shift = offset * bits
            elif pack_order == "high-nibble-first":
                shift = (values_per_word - 1 - offset) * bits
            else:
                raise ValueError(f"unknown pack order {pack_order!r}")
            word |= (q & mask) << shift
        words.append(word)
    return words


def encode_values(dtype, values):
    if dtype == "float32":
        return struct.pack(f"<{len(values)}f", *values)
    if dtype == "uint32":
        return struct.pack(f"<{len(values)}I", *values)
    raise ValueError(f"unsupported stored dtype {dtype!r}")


# ---------------------------------------------------------------------------
# Tiny model construction
# ---------------------------------------------------------------------------


class TinyModel:
    def __init__(self, config, matrices, vectors):
        self.config = config
        self.matrices = matrices
        self.vectors = vectors
        self.embed = matrices["model.embed_tokens.weight"]

    def required_logical_tensors(self):
        required = ["model.embed_tokens.weight", "model.norm.weight"]
        for layer in range(self.config["num_hidden_layers"]):
            prefix = f"model.layers.{layer}"
            required.extend(
                [
                    f"{prefix}.input_layernorm.weight",
                    f"{prefix}.post_attention_layernorm.weight",
                    f"{prefix}.self_attn.q_proj.weight",
                    f"{prefix}.self_attn.k_proj.weight",
                    f"{prefix}.self_attn.v_proj.weight",
                    f"{prefix}.self_attn.o_proj.weight",
                    f"{prefix}.mlp.gate_proj.weight",
                    f"{prefix}.mlp.up_proj.weight",
                    f"{prefix}.mlp.down_proj.weight",
                ]
            )
            if self.config["qk_norm"]:
                required.append(f"{prefix}.self_attn.q_norm.weight")
                required.append(f"{prefix}.self_attn.k_norm.weight")
        return required

    def tied_aliases(self):
        if not self.config["tie_word_embeddings"]:
            return []
        return [
            {
                "alias": "lm_head.weight",
                "target": "model.embed_tokens.weight",
            }
        ]


def build_model(seed, group_size, bits, pack_order, config):
    config = dict(config)
    hidden = config["hidden_size"]
    vocab = config["vocab_size"]
    layers = config["num_hidden_layers"]
    heads = config["num_attention_heads"]
    kv_heads = config["num_key_value_heads"]
    head_dim = config["head_dim"]
    intermediate = config["intermediate_size"]

    matrices = {}
    vectors = {}
    stored = {}

    def shape_of(rows, cols):
        return [rows, cols]

    def add_quantized_matrix(name, rows, cols):
        values = generate_quantized_values(seed, name, rows * cols)
        quantized = []
        scales = []
        biases = []
        dequantized = []
        for row in range(rows):
            start = row * cols
            row_values = values[start : start + cols]
            q_row, scale_row, bias_row = quantize_row(row_values, group_size, bits)
            quantized.extend(q_row)
            scales.extend(scale_row)
            biases.extend(bias_row)
            dequantized.extend(
                dequantize_row(q_row, scale_row, bias_row, group_size)
            )
        words = []
        words_per_row = cols // (32 // bits)
        for row in range(rows):
            start = row * cols
            row_values = quantized[start : start + cols]
            words.extend(pack_row(row_values, bits, pack_order))
        groups = cols // group_size
        parameter = name[: -len(".weight")]
        stored[name] = {
            "dtype": "uint32",
            "shape": [rows, words_per_row],
            "values": words,
            "role": "packed_affine_weight",
        }
        stored[f"{parameter}.scales"] = {
            "dtype": "float32",
            "shape": [rows, groups],
            "values": scales,
            "role": "affine_scale",
        }
        stored[f"{parameter}.biases"] = {
            "dtype": "float32",
            "shape": [rows, groups],
            "values": biases,
            "role": "affine_bias",
        }
        matrices[name] = dequantized

    def add_vector(name, size, positive=True):
        values = generate_norm_values(seed, name, size)
        vectors[name] = values
        stored[name] = {
            "dtype": "float32",
            "shape": [size],
            "values": values,
            "role": "norm_weight" if positive else "vector",
        }

    add_quantized_matrix("model.embed_tokens.weight", vocab, hidden)
    add_vector("model.norm.weight", hidden)

    for layer in range(layers):
        prefix = f"model.layers.{layer}"
        add_vector(f"{prefix}.input_layernorm.weight", hidden)
        add_vector(f"{prefix}.post_attention_layernorm.weight", hidden)
        add_quantized_matrix(
            f"{prefix}.self_attn.q_proj.weight", heads * head_dim, hidden
        )
        add_quantized_matrix(
            f"{prefix}.self_attn.k_proj.weight", kv_heads * head_dim, hidden
        )
        add_quantized_matrix(
            f"{prefix}.self_attn.v_proj.weight", kv_heads * head_dim, hidden
        )
        add_quantized_matrix(
            f"{prefix}.self_attn.o_proj.weight", hidden, heads * head_dim
        )
        if config["qk_norm"]:
            add_vector(f"{prefix}.self_attn.q_norm.weight", head_dim)
            add_vector(f"{prefix}.self_attn.k_norm.weight", head_dim)
        add_quantized_matrix(
            f"{prefix}.mlp.gate_proj.weight", intermediate, hidden
        )
        add_quantized_matrix(
            f"{prefix}.mlp.up_proj.weight", intermediate, hidden
        )
        add_quantized_matrix(
            f"{prefix}.mlp.down_proj.weight", hidden, intermediate
        )

    quantization = {
        "mode": "affine",
        "bits": bits,
        "group_size": group_size,
        "pack_order": pack_order,
        "word_dtype": "uint32",
        "scales_dtype": "float32",
        "biases_dtype": "float32",
        "semantics": "w = q * scale + bias; q is unsigned in [0, 2^bits - 1]",
        "packing": "row-major, values_per_word = 32 / bits",
    }
    model = TinyModel(config, matrices, vectors)
    return model, stored, quantization


def build_stored_and_inventory(stored, model):
    inventory = []
    for name in sorted(stored):
        entry = stored[name]
        inventory.append(
            {
                "name": name,
                "dtype": entry["dtype"],
                "shape": list(entry["shape"]),
                "role": entry["role"],
                "quantized": entry["dtype"] == "uint32",
            }
        )
    return inventory


def drop_tensor(stored, model, name):
    parameter = name[: -len(".weight")] if name.endswith(".weight") else name
    for candidate in (name, f"{parameter}.scales", f"{parameter}.biases"):
        stored.pop(candidate, None)
    model.matrices.pop(name, None)
    model.vectors.pop(name, None)


def validate_completeness(model):
    required = model.required_logical_tensors()
    missing = [name for name in required if name not in model.matrices and name not in model.vectors]
    if missing:
        for name in missing:
            print(
                f"inventory: missing required tensor '{name}'", file=sys.stderr
            )
        return missing
    extra = sorted((set(model.matrices) | set(model.vectors)) - set(required))
    if extra:
        for name in extra:
            print(f"inventory: unexpected tensor '{name}'", file=sys.stderr)
        return extra
    return []


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------


def build_tokenizer(normalization):
    specials = {
        "bos": {"token": "<|bos|>", "id": BOS_ID},
        "eos": {"token": "<|eos|>", "id": EOS_ID},
        "pad": {"token": "<|pad|>", "id": PAD_ID},
    }
    added = [{"token": "<|user|>", "id": USER_ID, "special": True}]

    def normalize(text):
        if normalization == "none":
            return text
        return unicodedata.normalize(normalization.upper(), text)

    def encode(text):
        text = normalize(text)
        out = []
        index = 0
        while index < len(text):
            matched = False
            for token in added:
                literal = token["token"]
                if text.startswith(literal, index):
                    out.append(token["id"])
                    index += len(literal)
                    matched = True
                    break
            if matched:
                continue
            out.extend(text[index].encode("utf-8"))
            index += 1
        return out

    def rendered(text):
        return [BOS_ID, USER_ID] + encode(text) + [EOS_ID]

    max_shape_text = "0123456789abcdef" * 4
    raw_fixtures = [
        ("raw_empty", "", False),
        ("raw_hello", "hello", False),
        ("templated_empty", "", True),
        ("templated_hello", "hello", True),
        ("whitespace", " \t\n\r  ", False),
        ("multilingual", "héllo 世界 🌍", False),
        ("added_token", "hi <|user|> there", False),
        ("special_literal", "<|eos|>", False),
        ("nfkc_probe", "ﬁ", False),
        ("max_shape", max_shape_text, False),
        ("bos_only", "", True),
        ("nonzero_position", "hi", False),
    ]
    fixtures = []
    for name, text, is_rendered in raw_fixtures:
        ids = rendered(text) if is_rendered else encode(text)
        entry = {"name": name, "text": text, "rendered": is_rendered, "ids": ids}
        if name == "nonzero_position":
            entry["start_position"] = 4
        fixtures.append(entry)
    # bos_only is a template-free literal BOS token sequence.
    for entry in fixtures:
        if entry["name"] == "bos_only":
            entry["rendered"] = False
            entry["ids"] = [BOS_ID]
    tokenizer = {
        "kind": "byte-level",
        "normalization": normalization,
        "byte_fallback": True,
        "special_token_matching": "added-only",
        "special_tokens": specials,
        "added_tokens": added,
        "template": {
            "name": "tiny-chatml",
            "policy": (
                "prefix ids + byte-encoded user text + suffix ids; special "
                "tokens are injected, never parsed from user text"
            ),
            "prefix_ids": [BOS_ID, USER_ID],
            "suffix_ids": [EOS_ID],
        },
        "fixtures": fixtures,
    }
    return tokenizer


# ---------------------------------------------------------------------------
# Reference forward pass
# ---------------------------------------------------------------------------


def rmsnorm_vec(vector, weight, eps, rnd):
    mean_square = sum(v * v for v in vector) / len(vector)
    inverse = 1.0 / math.sqrt(mean_square + eps)
    return [rnd(vector[i] * inverse * weight[i]) for i in range(len(vector))]


def matvec(vector, matrix, rnd):
    return [
        rnd(sum(vector[i] * row[i] for i in range(len(vector))))
        for row in matrix
    ]


def silu(value):
    if value >= 0.0:
        return value / (1.0 + math.exp(-value))
    exponential = math.exp(value)
    return value * exponential / (1.0 + exponential)


def softmax(scores, rnd):
    highest = max(scores)
    exponentials = [math.exp(score - highest) for score in scores]
    total = sum(exponentials)
    return [rnd(value / total) for value in exponentials]


def argmax_margin(logits):
    best = 0
    for index in range(1, len(logits)):
        if logits[index] > logits[best]:
            best = index
    second = None
    for index, value in enumerate(logits):
        if index == best:
            continue
        if second is None or value > logits[second]:
            second = index
    margin = logits[best] - logits[second] if second is not None else math.inf
    return best, margin


class Session:
    def __init__(self, model, dtype):
        self.model = model
        self.rnd = ROUNDERS[dtype]
        config = model.config
        self.hidden = config["hidden_size"]
        self.layers = config["num_hidden_layers"]
        self.heads = config["num_attention_heads"]
        self.kv_heads = config["num_key_value_heads"]
        self.head_dim = config["head_dim"]
        self.intermediate = config["intermediate_size"]
        self.eps = config["rms_norm_eps"]
        self.theta = config["rope_theta"]
        self.qk_norm = config["qk_norm"]
        self.rope_convention = config.get("rope_convention", "interleaved")
        vocab = config["vocab_size"]
        embed_flat = model.matrices["model.embed_tokens.weight"]
        self.embed = [
            [
                self.rnd(embed_flat[token * self.hidden + dim])
                for dim in range(self.hidden)
            ]
            for token in range(vocab)
        ]
        self.weights = {}
        for name, flat in model.matrices.items():
            shape = self._matrix_shape(name)
            rows, cols = shape
            self.weights[name] = [
                [self.rnd(flat[row * cols + col]) for col in range(cols)]
                for row in range(rows)
            ]
        self.vectors = {
            name: [self.rnd(value) for value in values]
            for name, values in model.vectors.items()
        }
        self.inverse_frequency = [
            1.0 / (self.theta ** (2 * index / self.head_dim))
            for index in range(self.head_dim // 2)
        ]
        self.cache_k = [
            [[] for _ in range(self.kv_heads)] for _ in range(self.layers)
        ]
        self.cache_v = [
            [[] for _ in range(self.kv_heads)] for _ in range(self.layers)
        ]

    def _matrix_shape(self, name):
        config = self.model.config
        hidden = config["hidden_size"]
        heads = config["num_attention_heads"]
        kv_heads = config["num_key_value_heads"]
        head_dim = config["head_dim"]
        intermediate = config["intermediate_size"]
        if name == "model.embed_tokens.weight":
            return config["vocab_size"], hidden
        suffix = name.split(".", 1)[1]
        if suffix.endswith("q_proj.weight"):
            return heads * head_dim, hidden
        if suffix.endswith("k_proj.weight") or suffix.endswith("v_proj.weight"):
            return kv_heads * head_dim, hidden
        if suffix.endswith("o_proj.weight"):
            return hidden, heads * head_dim
        if suffix.endswith("gate_proj.weight") or suffix.endswith("up_proj.weight"):
            return intermediate, hidden
        if suffix.endswith("down_proj.weight"):
            return hidden, intermediate
        raise KeyError(name)

    def rope(self, vector, position):
        out = [0.0] * len(vector)
        if self.rope_convention == "split-half":
            half = len(vector) // 2
            for index in range(half):
                angle = position * self.inverse_frequency[index]
                cosine = math.cos(angle)
                sine = math.sin(angle)
                first = vector[index]
                second = vector[index + half]
                out[index] = self.rnd(first * cosine - second * sine)
                out[index + half] = self.rnd(first * sine + second * cosine)
            return out
        for index in range(len(vector) // 2):
            angle = position * self.inverse_frequency[index]
            cosine = math.cos(angle)
            sine = math.sin(angle)
            even = vector[2 * index]
            odd = vector[2 * index + 1]
            out[2 * index] = self.rnd(even * cosine - odd * sine)
            out[2 * index + 1] = self.rnd(even * sine + odd * cosine)
        return out

    def _rows(self, name):
        return self.weights[name]

    def _vector(self, name):
        return self.vectors[name]

    def _slice_hidden(self, rows, positions, dims):
        return [rows[p][d] for p in positions for d in dims]

    def _slice_heads(self, rows, positions, heads, dims):
        return [
            rows[p][head][dim]
            for p in positions
            for head in heads
            for dim in dims
        ]

    def _slice_cache(self, cache_layer, positions, heads, dims):
        return [
            cache_layer[head][p][dim]
            for p in positions
            for head in heads
            for dim in dims
        ]

    def forward(self, token_ids, positions):
        config = self.model.config
        hidden = self.hidden
        heads = self.heads
        kv_heads = self.kv_heads
        head_dim = self.head_dim
        intermediate = self.intermediate
        rnd = self.rnd
        sequence = len(token_ids)
        past = len(self.cache_k[0][0])
        position_indices = sorted({0, sequence - 1})
        dims_hidden = list(range(min(8, hidden)))
        dims_four = list(range(min(4, head_dim)))
        dims_eight = list(range(min(8, intermediate)))
        q_heads = list(range(min(2, heads)))
        kv_head_range = list(range(kv_heads))

        h = [
            [rnd(self.embed[token][dim]) for dim in range(hidden)]
            for token in token_ids
        ]
        capture = {"embedding": self._slice_hidden(h, position_indices, dims_hidden)}

        for layer in range(self.layers):
            prefix = f"model.layers.{layer}"
            capture_prefix = f"layers.{layer}"
            normed = [
                rmsnorm_vec(
                    h[token],
                    self._vector(f"{prefix}.input_layernorm.weight"),
                    self.eps,
                    rnd,
                )
                for token in range(sequence)
            ]
            capture[f"{capture_prefix}.attn_norm"] = self._slice_hidden(
                normed, position_indices, dims_hidden
            )
            q_all = []
            k_all = []
            v_all = []
            for token in range(sequence):
                position = positions[token]
                q_flat = matvec(
                    normed[token],
                    self._rows(f"{prefix}.self_attn.q_proj.weight"),
                    rnd,
                )
                q_heads_vectors = [
                    q_flat[head * head_dim : (head + 1) * head_dim]
                    for head in range(heads)
                ]
                if self.qk_norm:
                    q_heads_vectors = [
                        rmsnorm_vec(
                            q_heads_vectors[head],
                            self._vector(f"{prefix}.self_attn.q_norm.weight"),
                            self.eps,
                            rnd,
                        )
                        for head in range(heads)
                    ]
                q_heads_vectors = [
                    self.rope(q_heads_vectors[head], position)
                    for head in range(heads)
                ]
                k_flat = matvec(
                    normed[token],
                    self._rows(f"{prefix}.self_attn.k_proj.weight"),
                    rnd,
                )
                k_heads_vectors = [
                    k_flat[head * head_dim : (head + 1) * head_dim]
                    for head in range(kv_heads)
                ]
                if self.qk_norm:
                    k_heads_vectors = [
                        rmsnorm_vec(
                            k_heads_vectors[head],
                            self._vector(f"{prefix}.self_attn.k_norm.weight"),
                            self.eps,
                            rnd,
                        )
                        for head in range(kv_heads)
                    ]
                k_heads_vectors = [
                    self.rope(k_heads_vectors[head], position)
                    for head in range(kv_heads)
                ]
                v_flat = matvec(
                    normed[token],
                    self._rows(f"{prefix}.self_attn.v_proj.weight"),
                    rnd,
                )
                v_heads_vectors = [
                    v_flat[head * head_dim : (head + 1) * head_dim]
                    for head in range(kv_heads)
                ]
                for head in range(kv_heads):
                    self.cache_k[layer][head].append(k_heads_vectors[head])
                    self.cache_v[layer][head].append(v_heads_vectors[head])
                q_all.append(q_heads_vectors)
                k_all.append(k_heads_vectors)
                v_all.append(v_heads_vectors)

            capture[f"{capture_prefix}.q_rot"] = self._slice_heads(
                q_all, position_indices, q_heads, dims_four
            )
            capture[f"{capture_prefix}.k_rot"] = self._slice_heads(
                k_all, position_indices, kv_head_range, dims_four
            )
            capture[f"{capture_prefix}.v"] = self._slice_heads(
                v_all, position_indices, kv_head_range, dims_four
            )

            attn_out = []
            for token in range(sequence):
                allowed = past + token + 1
                head_outputs = []
                for query_head in range(heads):
                    kv_head = query_head // (heads // kv_heads)
                    query = q_all[token][query_head]
                    scores = []
                    for key in range(allowed):
                        cached = self.cache_k[layer][kv_head][key]
                        dot = sum(
                            query[dim] * cached[dim] for dim in range(head_dim)
                        )
                        scores.append(rnd(dot / math.sqrt(head_dim)))
                    probabilities = softmax(scores, rnd)
                    head_output = []
                    for dim in range(head_dim):
                        value = 0.0
                        for key in range(allowed):
                            value += (
                                probabilities[key]
                                * self.cache_v[layer][kv_head][key][dim]
                            )
                        head_output.append(rnd(value))
                    head_outputs.append(head_output)
                flattened = [value for head in head_outputs for value in head]
                attn_out.append(
                    matvec(
                        flattened,
                        self._rows(f"{prefix}.self_attn.o_proj.weight"),
                        rnd,
                    )
                )
            capture[f"{capture_prefix}.attn_out"] = self._slice_hidden(
                attn_out, position_indices, dims_hidden
            )
            h = [
                [
                    rnd(h[token][dim] + attn_out[token][dim])
                    for dim in range(hidden)
                ]
                for token in range(sequence)
            ]
            capture[f"{capture_prefix}.residual1"] = self._slice_hidden(
                h, position_indices, dims_hidden
            )
            ffn_norm = [
                rmsnorm_vec(
                    h[token],
                    self._vector(f"{prefix}.post_attention_layernorm.weight"),
                    self.eps,
                    rnd,
                )
                for token in range(sequence)
            ]
            capture[f"{capture_prefix}.ffn_norm"] = self._slice_hidden(
                ffn_norm, position_indices, dims_hidden
            )
            gate = [
                matvec(
                    ffn_norm[token],
                    self._rows(f"{prefix}.mlp.gate_proj.weight"),
                    rnd,
                )
                for token in range(sequence)
            ]
            up = [
                matvec(
                    ffn_norm[token],
                    self._rows(f"{prefix}.mlp.up_proj.weight"),
                    rnd,
                )
                for token in range(sequence)
            ]
            capture[f"{capture_prefix}.gate"] = self._slice_hidden(
                gate, position_indices, dims_eight
            )
            capture[f"{capture_prefix}.up"] = self._slice_hidden(
                up, position_indices, dims_eight
            )
            activated = [
                [
                    rnd(silu(gate[token][index]) * up[token][index])
                    for index in range(intermediate)
                ]
                for token in range(sequence)
            ]
            ffn_out = [
                matvec(
                    activated[token],
                    self._rows(f"{prefix}.mlp.down_proj.weight"),
                    rnd,
                )
                for token in range(sequence)
            ]
            capture[f"{capture_prefix}.ffn_out"] = self._slice_hidden(
                ffn_out, position_indices, dims_hidden
            )
            h = [
                [
                    rnd(h[token][dim] + ffn_out[token][dim])
                    for dim in range(hidden)
                ]
                for token in range(sequence)
            ]
            capture[f"{capture_prefix}.residual2"] = self._slice_hidden(
                h, position_indices, dims_hidden
            )
            cache_positions = sorted({0, len(self.cache_k[layer][0]) - 1})
            capture[f"{capture_prefix}.k_cache"] = self._slice_cache(
                self.cache_k[layer], cache_positions, kv_head_range, dims_four
            )
            capture[f"{capture_prefix}.v_cache"] = self._slice_cache(
                self.cache_v[layer], cache_positions, kv_head_range, dims_four
            )

        final = rmsnorm_vec(
            h[-1], self._vector("model.norm.weight"), self.eps, rnd
        )
        logits = matvec(final, self.embed, rnd)
        capture["final_norm"] = [final[dim] for dim in dims_hidden]
        capture["logits"] = logits

        # The top-level per-layer stages are a convenience view of layer 0.
        # The authoritative per-layer slices live under layers.{n}.{stage}.
        for stage in PER_LAYER_STAGES:
            capture[stage] = capture[f"layers.0.{stage}"]
        return capture, logits


# ---------------------------------------------------------------------------
# Oracle export
# ---------------------------------------------------------------------------


def selection_descriptor(config):
    return {
        "layer": list(range(config["num_hidden_layers"])),
        "axes": {
            "hidden": "[position, hidden]",
            "qkv": "[position, head, head_dim]",
            "cache": "[cache_position, kv_head, head_dim]",
            "logits": "[vocab]",
        },
        "positions": [0, -1],
        "dims": list(range(min(8, config["hidden_size"]))),
        "heads": list(range(config["num_key_value_heads"])),
        "q_heads": list(range(min(2, config["num_attention_heads"]))),
        "cache_positions": [0, -1],
        "notes": (
            "Slices are flattened row-major in the order position, head, dim. "
            "-1 denotes the last position. Logits always export the final "
            "position across the full vocabulary."
        ),
    }


def run_sequence(model, fixture, decode_steps):
    config = model.config
    token_ids = list(fixture["ids"])
    start = fixture.get("start_position", 0)
    positions = [start + index for index in range(len(token_ids))]

    sessions = {dtype: Session(model, dtype) for dtype in DTYPES}
    reference_session = Session(model, REFERENCE_DTYPE)
    captures = {dtype: None for dtype in DTYPES}

    for dtype, session in sessions.items():
        captures[dtype], _ = session.forward(token_ids, positions)
    reference_captures = [reference_session.forward(token_ids, positions)[0]]

    selection = selection_descriptor(config)
    prefill = {
        "name": fixture["name"],
        "kind": "prefill",
        "token_ids": token_ids,
        "positions": positions,
        "start_position": start,
        "selection": selection,
        "stages": {
            stage: {dtype: captures[dtype][stage] for dtype in DTYPES}
            for stage in stage_keys(config)
        },
    }
    best, margin = argmax_margin(captures["float32"]["logits"])
    prefill["greedy"] = {"argmax": best, "top1_margin": margin}

    records = [prefill]
    margins = [margin]

    next_token = best
    next_position = start + len(token_ids)
    for _ in range(decode_steps):
        decode_ids = [next_token]
        decode_positions = [next_position]
        step_captures = {}
        for dtype, session in sessions.items():
            step_captures[dtype], _ = session.forward(decode_ids, decode_positions)
        reference_captures.append(
            reference_session.forward(decode_ids, decode_positions)[0]
        )
        record = {
            "name": fixture["name"],
            "kind": "decode",
            "token_ids": decode_ids,
            "positions": decode_positions,
            "start_position": next_position,
            "selection": selection,
            "stages": {
                stage: {dtype: step_captures[dtype][stage] for dtype in DTYPES}
                for stage in stage_keys(config)
            },
        }
        best, margin = argmax_margin(step_captures["float32"]["logits"])
        record["greedy"] = {"argmax": best, "top1_margin": margin}
        records.append(record)
        margins.append(margin)
        next_token = best
        next_position += 1
    return records, margins, reference_captures


def stage_keys(config):
    keys = list(REQUIRED_STAGES)
    for layer in range(config["num_hidden_layers"]):
        for stage in PER_LAYER_STAGES:
            keys.append(f"layers.{layer}.{stage}")
    return keys


def compute_tolerances(records, references, config):
    tolerances = {}
    for dtype in DTYPES:
        tolerances[dtype] = {}
        for stage in stage_keys(config):
            max_abs = 0.0
            stage_scale = 0.0
            for record, reference in zip(records, references):
                emulated = record["stages"][stage][dtype]
                expected = reference[stage]
                for index, value in enumerate(emulated):
                    difference = abs(value - expected[index])
                    max_abs = max(max_abs, difference)
                    stage_scale = max(stage_scale, abs(expected[index]))
            # Relative tolerance is bounded against the stage's magnitude, so
            # near-zero elements cannot inflate it without bound.
            max_rel = max_abs / max(stage_scale, 1e-12)
            floor_atol, floor_rtol = TOLERANCE_FLOORS[dtype]
            tolerances[dtype][stage] = {
                "atol": ceil_significant(max(4.0 * max_abs, floor_atol)),
                "rtol": ceil_significant(max(4.0 * max_rel, floor_rtol)),
                "observed_max_abs": max_abs,
                "observed_max_rel": max_rel,
                "stage_scale": stage_scale,
            }
    return tolerances


def ceil_significant(value, significant=2):
    if value <= 0.0:
        return 0.0
    exponent = math.floor(math.log10(value))
    scale = 10 ** (exponent - significant + 1)
    return math.ceil(value / scale) * scale


def build_oracle(model, tokenizer):
    fixtures = {entry["name"]: entry for entry in tokenizer["fixtures"]}
    prefill_names = [
        "templated_hello",
        "templated_empty",
        "multilingual",
        "whitespace",
        "nonzero_position",
        "max_shape",
    ]
    decode_names = {"templated_hello": 3, "multilingual": 3}
    prefill_records = []
    decode_records = []
    all_records = []
    all_references = []
    all_margins = []
    for name in prefill_names:
        steps = decode_names.get(name, 0)
        records, margins, references = run_sequence(
            model, fixtures[name], steps
        )
        prefill_records.append(records[0])
        decode_records.extend(records[1:])
        all_records.extend(records)
        all_references.extend(references)
        all_margins.extend(margins)
    tolerances = compute_tolerances(all_records, all_references, model.config)
    top1_margin_min = min(all_margins)
    near_tie = {
        "logits": [1.0, 1.0 + 1e-4],
        "expected_argmax": 0,
        "policy": "lowest-index-wins",
        "note": "synthetic numeric diagnostic; not a model output",
    }
    return {
        "enabled": True,
        "stages": list(REQUIRED_STAGES),
        "selection": selection_descriptor(model.config),
        "prefill": prefill_records,
        "decode": decode_records,
        "tolerances": tolerances,
        "greedy": {
            "top1_margin_min": top1_margin_min,
            "policy": "lowest-index-wins",
            "near_tie": near_tie,
        },
    }


# ---------------------------------------------------------------------------
# Serialization and manifests
# ---------------------------------------------------------------------------


def weight_stream(stored):
    stream = hashlib.sha256()
    for name in sorted(stored):
        entry = stored[name]
        stream.update(name.encode("utf-8"))
        stream.update(b"\0")
        stream.update(entry["dtype"].encode("utf-8"))
        stream.update(b"\0")
        stream.update(canonical_json(entry["shape"]).encode("utf-8"))
        stream.update(b"\0")
        stream.update(encode_values(entry["dtype"], entry["values"]))
    return "sha256:" + stream.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")
    path.write_bytes(data)
    return {
        "path": path.name,
        "sha256": "sha256:" + hashlib.sha256(data).hexdigest(),
        "bytes": len(data),
    }


def write_fixture(
    out, model, stored, quantization, tokenizer, oracle, seed, slim_manifest=False
):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    inventory = build_stored_and_inventory(stored, model)
    tied = model.tied_aliases()

    weights_dir = out / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    binary = bytearray()
    index_entries = []
    for name in sorted(stored):
        entry = stored[name]
        encoded = encode_values(entry["dtype"], entry["values"])
        index_entries.append(
            {
                "name": name,
                "dtype": entry["dtype"],
                "shape": list(entry["shape"]),
                "role": entry["role"],
                "quantized": entry["dtype"] == "uint32",
                "offset_bytes": len(binary),
                "nbytes": len(encoded),
            }
        )
        binary.extend(encoded)
    (weights_dir / "tensors.bin").write_bytes(bytes(binary))
    tensors_entry = {
        "path": "weights/tensors.bin",
        "sha256": "sha256:" + hashlib.sha256(bytes(binary)).hexdigest(),
        "bytes": len(binary),
    }
    index_entry = write_json(
        weights_dir / "index.json",
        {
            "schema": "edgellm.tiny-fixture-index/1",
            "tensors": index_entries,
            "tied_aliases": tied,
            "byte_order": "little-endian",
        },
    )
    index_entry["path"] = "weights/index.json"
    tokenizer_entry = write_json(out / "tokenizer.json", tokenizer)
    tokenizer_entry["path"] = "tokenizer.json"
    oracle_entry = write_json(out / "oracle" / "slices.json", oracle)
    oracle_entry["path"] = "oracle/slices.json"

    config = model.config
    digests = {
        "config_sha256": digest_json(config),
        "weight_sha256": weight_stream(stored),
        "tokenizer_sha256": digest_json(tokenizer),
        "quantization_sha256": digest_json(quantization),
        "inventory_sha256": digest_json(
            {"tensor_inventory": inventory, "tied_aliases": tied}
        ),
        "fixture_sha256": digest_json(
            {
                "config": config,
                "tokenizer": tokenizer,
                "quantization": quantization,
                "tensor_inventory": inventory,
                "tied_aliases": tied,
                "oracle_structure": {
                    "stages": oracle.get("stages"),
                    "selection": oracle.get("selection"),
                    "prefill_names": [
                        record["name"] for record in oracle.get("prefill", [])
                    ],
                    "decode_names": [
                        record["name"] for record in oracle.get("decode", [])
                    ],
                },
            }
        ),
    }
    manifest_oracle = oracle
    if slim_manifest:
        manifest_oracle = {
            "enabled": oracle.get("enabled", False),
            "stages": oracle.get("stages"),
            "selection": oracle.get("selection"),
            "tolerances": oracle.get("tolerances"),
            "greedy": oracle.get("greedy"),
            "data_file": "oracle/slices.json",
            "record_counts": {
                "prefill": len(oracle.get("prefill", [])),
                "decode": len(oracle.get("decode", [])),
            },
        }
    architecture = config["architecture"]
    display_name = {
        "tiny-gqa": "Tiny seeded GQA decoder (synthetic)",
        "qwen3": "Seeded Qwen3 decoder with per-head Q/K norms (synthetic)",
    }[architecture]
    manifest = {
        "schema": SCHEMA,
        "id": architecture,
        "display_name": display_name,
        "architecture": architecture,
        "revision": {
            "repository": f"generated://{architecture}",
            "commit": f"synthetic-{GENERATOR_VERSION}",
            "status": "PASS",
            "reason": "generated deterministically from the recorded seed",
        },
        "license": {
            "spdx": "Apache-2.0",
            "source": "generated in-repository; no third-party weights",
            "redistribution": "checked in; synthetic weights only",
        },
        "availability": {
            "status": "PASS",
            "reason": "generated offline from the recorded seed",
            "checked_at": "2026-12-02",
            "host": platform.platform(),
        },
        "config": config,
        "tokenizer": tokenizer,
        "quantization": quantization,
        "tensor_inventory": inventory,
        "tied_aliases": tied,
        "files": [
            tensors_entry,
            index_entry,
            tokenizer_entry,
            oracle_entry,
        ],
        "digests": digests,
        "oracle": manifest_oracle,
        "generator": {
            "tool": "tools/oracle/export_fixture.py",
            "version": GENERATOR_VERSION,
            "seed": seed,
            "python": platform.python_version(),
        },
        "verification": {
            "weight_regeneration": "PASS",
            "token_ids": "PASS",
            "oracle": "PASS" if oracle.get("enabled") else "NOT_RUN",
            "real_model_files": "N/A",
        },
    }
    return manifest


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def run_generate(args):
    config = QWEN3_CONFIG if args.architecture == "qwen3" else DEFAULT_CONFIG
    model, stored, quantization = build_model(
        args.seed, args.group_size, args.bits, args.pack_order, config
    )
    if args.drop_tensor:
        drop_tensor(stored, model, args.drop_tensor)
    missing = validate_completeness(model)
    if missing:
        return 4
    tokenizer = build_tokenizer(args.tokenizer_normalization)
    if args.no_oracle:
        oracle = {
            "enabled": False,
            "stages": list(REQUIRED_STAGES),
            "selection": selection_descriptor(model.config),
            "prefill": [],
            "decode": [],
            "tolerances": {},
            "greedy": {
                "top1_margin_min": 0.0,
                "policy": "lowest-index-wins",
                "near_tie": {
                    "logits": [1.0, 1.0 + 1e-4],
                    "expected_argmax": 0,
                    "policy": "lowest-index-wins",
                    "note": "synthetic numeric diagnostic; not a model output",
                },
            },
        }
    else:
        oracle = build_oracle(model, tokenizer)
    manifest = write_fixture(
        args.out,
        model,
        stored,
        quantization,
        tokenizer,
        oracle,
        args.seed,
        slim_manifest=args.slim_manifest,
    )
    manifest_path = Path(args.manifest_out) if args.manifest_out else (
        Path(args.out) / "manifest.json"
    )
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        f"generated {manifest['id']}: "
        f"weight_sha256={manifest['digests']['weight_sha256']} "
        f"tensors={len(manifest['tensor_inventory'])} "
        f"prefill={len(oracle['prefill'])} decode={len(oracle['decode'])}"
    )
    return 0


def run_verify(args):
    manifest_path = Path(args.manifest)
    if not manifest_path.exists():
        print(f"missing lock: {manifest_path}", file=sys.stderr)
        return 3
    try:
        expected = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        print(f"invalid lock {manifest_path}: {error}", file=sys.stderr)
        return 3
    generator = expected.get("generator", {})
    quantization = expected.get("quantization", {})
    tokenizer = expected.get("tokenizer", {})
    arguments = argparse.Namespace(
        out=args.out,
        seed=generator.get("seed", DEFAULT_SEED),
        group_size=quantization.get("group_size", DEFAULT_GROUP_SIZE),
        bits=quantization.get("bits", DEFAULT_BITS),
        pack_order=quantization.get("pack_order", DEFAULT_PACK_ORDER),
        tokenizer_normalization=tokenizer.get("normalization", "none"),
        architecture=expected.get("architecture", "tiny-gqa"),
        drop_tensor=None,
        no_oracle=args.no_oracle,
        manifest_out=None,
        slim_manifest=False,
    )
    status = run_generate(arguments)
    if status != 0:
        return status
    actual_path = Path(args.out) / "manifest.json"
    actual = json.loads(actual_path.read_text(encoding="utf-8"))
    for field in (
        "config_sha256",
        "weight_sha256",
        "tokenizer_sha256",
        "quantization_sha256",
        "inventory_sha256",
        "fixture_sha256",
    ):
        if expected["digests"].get(field) != actual["digests"].get(field):
            print(
                f"mismatch: {field} "
                f"expected={expected['digests'].get(field)} "
                f"actual={actual['digests'].get(field)}",
                file=sys.stderr,
            )
            return 2
    expected_fixtures = {
        entry["name"]: entry["ids"] for entry in tokenizer.get("fixtures", [])
    }
    actual_fixtures = {
        entry["name"]: entry["ids"]
        for entry in actual["tokenizer"].get("fixtures", [])
    }
    if expected_fixtures != actual_fixtures:
        for name in sorted(expected_fixtures):
            if expected_fixtures[name] != actual_fixtures.get(name):
                print(
                    f"mismatch: tokenizer.fixtures.{name} "
                    f"expected={expected_fixtures[name]} "
                    f"actual={actual_fixtures.get(name)}",
                    file=sys.stderr,
                )
                return 2
    print(f"verified {manifest_path}: all deterministic digests match")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser("generate")
    generate.add_argument("--out", required=True)
    generate.add_argument("--manifest-out", default=None)
    generate.add_argument("--seed", type=int, default=DEFAULT_SEED)
    generate.add_argument(
        "--architecture",
        choices=("tiny-gqa", "qwen3"),
        default="tiny-gqa",
        help="synthetic recipe to generate (default: tiny-gqa)",
    )
    generate.add_argument("--group-size", type=int, default=DEFAULT_GROUP_SIZE)
    generate.add_argument("--bits", type=int, default=DEFAULT_BITS)
    generate.add_argument(
        "--pack-order",
        choices=("low-nibble-first", "high-nibble-first"),
        default=DEFAULT_PACK_ORDER,
    )
    generate.add_argument(
        "--tokenizer-normalization",
        choices=("none", "nfkc", "nfd", "nfc", "nfkd"),
        default="none",
    )
    generate.add_argument("--drop-tensor", default=None)
    generate.add_argument("--no-oracle", action="store_true")
    generate.add_argument(
        "--slim-manifest",
        action="store_true",
        help="omit inline oracle records and point at oracle/slices.json",
    )
    generate.set_defaults(func=run_generate)

    verify = subparsers.add_parser("verify")
    verify.add_argument("--manifest", required=True)
    verify.add_argument("--out", required=True)
    verify.add_argument("--no-oracle", action="store_true")
    verify.set_defaults(func=run_verify)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, KeyError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 5


if __name__ == "__main__":
    sys.exit(main())
