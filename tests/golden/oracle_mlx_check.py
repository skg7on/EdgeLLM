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

"""T-M0-03: re-run the tiny fixture through mlx.core and check the oracle.

This is an independent numerical check, not a replacement for the pinned
MLX-LM real-model oracle. It dequantizes the packed fixture, executes the same
GQA/RoPE/SwiGLU graph in float32, float16 and bfloat16, and compares the
exported prefill slices against the frozen tolerances.

The default device is ``cpu``: on the pinned MLX 0.30.5 Apple build, small
float32 GPU matmuls are materially less accurate than the CPU path (see
``artifacts/M0/M0.03/gpu_precision.md``), so the GPU run is a calibration
exercise, not the numerical reference. Pass ``--device gpu`` to reproduce it.

Exit codes: 0 pass, 1 numerical failure, 77 skip (MLX or numpy unavailable).
"""

import argparse
import json
import struct
import sys
from pathlib import Path

STAGES = (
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


def stage_keys(config):
    keys = list(STAGES)
    for layer in range(config["num_hidden_layers"]):
        for stage in PER_LAYER_STAGES:
            keys.append(f"layers.{layer}.{stage}")
    return keys


def load_fixture(fixture_dir):
    manifest = json.loads(
        (fixture_dir / "manifest.json").read_text(encoding="utf-8")
    )
    if "prefill" not in manifest.get("oracle", {}):
        # The committed fixture uses a slim manifest that points at the
        # oracle slices; the full lock lives under fixtures/manifests/.
        manifest["oracle"] = json.loads(
            (fixture_dir / "oracle" / "slices.json").read_text(
                encoding="utf-8"
            )
        )
    index = json.loads(
        (fixture_dir / "weights" / "index.json").read_text(encoding="utf-8")
    )
    blob = (fixture_dir / "weights" / "tensors.bin").read_bytes()
    tensors = {}
    for entry in index["tensors"]:
        start = entry["offset_bytes"]
        raw = blob[start : start + entry["nbytes"]]
        if entry["dtype"] == "float32":
            values = struct.unpack(f"<{len(raw) // 4}f", raw)
            tensors[entry["name"]] = (entry["shape"], list(values))
        elif entry["dtype"] == "uint32":
            values = struct.unpack(f"<{len(raw) // 4}I", raw)
            tensors[entry["name"]] = (entry["shape"], list(values))
        else:
            raise ValueError(f"unsupported stored dtype {entry['dtype']}")
    return manifest, tensors


def reshape(shape, values):
    import numpy as np

    return np.asarray(values, dtype=np.float32).reshape(shape)


def dequantize(tensors, base, bits, group_size):
    import numpy as np

    parameter = base[: -len(".weight")] if base.endswith(".weight") else base
    word_shape, words = tensors[base]
    scales_shape, scales = tensors[f"{parameter}.scales"]
    biases_shape, biases = tensors[f"{parameter}.biases"]
    packed = np.asarray(words, dtype=np.uint32).reshape(word_shape)
    scale_array = np.asarray(scales, dtype=np.float32).reshape(scales_shape)
    bias_array = np.asarray(biases, dtype=np.float32).reshape(biases_shape)
    rows, words_per_row = packed.shape
    values_per_word = 32 // bits
    in_features = words_per_row * values_per_word
    q = np.zeros((rows, in_features), dtype=np.uint8)
    mask = (1 << bits) - 1
    for offset in range(values_per_word):
        q[:, offset::values_per_word] = (
            (packed >> (offset * bits)) & mask
        ).astype(np.uint8)
    groups = scale_array.shape[1]
    scale = np.repeat(scale_array, group_size, axis=1)[:, :in_features]
    bias = np.repeat(bias_array, group_size, axis=1)[:, :in_features]
    return q.astype(np.float32) * scale + bias


def build_weights(manifest, tensors):
    config = manifest["config"]
    quantization = manifest["quantization"]
    bits = int(quantization["bits"])
    group_size = int(quantization["group_size"])
    matrices = {}
    vectors = {}
    matrices["model.embed_tokens.weight"] = dequantize(
        tensors, "model.embed_tokens.weight", bits, group_size
    )
    vectors["model.norm.weight"] = reshape(
        *tensors["model.norm.weight"]
    )
    for layer in range(config["num_hidden_layers"]):
        prefix = f"model.layers.{layer}"
        for name in (
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.o_proj.weight",
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
        ):
            matrices[f"{prefix}.{name}"] = dequantize(
                tensors, f"{prefix}.{name}", bits, group_size
            )
        for name in (
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
        ):
            vectors[f"{prefix}.{name}"] = reshape(
                *tensors[f"{prefix}.{name}"]
            )
        if config["qk_norm"]:
            for name in (
                "self_attn.q_norm.weight",
                "self_attn.k_norm.weight",
            ):
                vectors[f"{prefix}.{name}"] = reshape(
                    *tensors[f"{prefix}.{name}"]
                )
    return matrices, vectors


def run_mlx(manifest, matrices, vectors, token_ids, positions, dtype_name):
    import mlx.core as mx
    import numpy as np

    dtype = {
        "float32": mx.float32,
        "float16": mx.float16,
        "bfloat16": mx.bfloat16,
    }[dtype_name]

    def array(value):
        return mx.array(np.asarray(value, dtype=np.float32), dtype=dtype)

    config = manifest["config"]
    hidden = config["hidden_size"]
    heads = config["num_attention_heads"]
    kv_heads = config["num_key_value_heads"]
    head_dim = config["head_dim"]
    intermediate = config["intermediate_size"]
    eps = config["rms_norm_eps"]
    theta = config["rope_theta"]
    qk_norm = config["qk_norm"]
    sequence = len(token_ids)

    def rmsnorm(x, weight):
        # RMSNorm accumulation must be fp32: squaring a ~7k activation would
        # overflow fp16 even though the normalized output is representable.
        x32 = x.astype(mx.float32)
        weight32 = weight.astype(mx.float32)
        normed = (
            x32
            * mx.rsqrt(mx.mean(x32 * x32, axis=-1, keepdims=True) + eps)
            * weight32
        )
        return normed.astype(dtype)

    def rope(x, position_values, n_heads):
        # x: [sequence, n_heads, head_dim]
        inverse = np.array(
            [
                1.0 / (theta ** (2 * index / head_dim))
                for index in range(head_dim // 2)
            ],
            dtype=np.float32,
        )
        angles = np.asarray(position_values, dtype=np.float32)[:, None] * inverse[
            None, :
        ]
        cosine = mx.array(np.cos(angles), dtype=dtype)
        sine = mx.array(np.sin(angles), dtype=dtype)
        even = x[..., 0::2]
        odd = x[..., 1::2]
        cosine = cosine[:, None, :]
        sine = sine[:, None, :]
        out_even = even * cosine - odd * sine
        out_odd = even * sine + odd * cosine
        stacked = mx.stack([out_even, out_odd], axis=-1)
        return stacked.reshape(sequence, n_heads, head_dim)

    embed = array(matrices["model.embed_tokens.weight"])
    h = embed[mx.array(np.asarray(token_ids, dtype=np.int32))]
    captures = {"embedding": h}

    mask = mx.array(
        np.tril(np.ones((sequence, sequence), dtype=np.float32)), dtype=dtype
    )
    for layer in range(config["num_hidden_layers"]):
        prefix = f"model.layers.{layer}"
        normed = rmsnorm(h, array(vectors[f"{prefix}.input_layernorm.weight"]))
        captures[f"layers.{layer}.attn_norm"] = normed
        q = normed @ array(matrices[f"{prefix}.self_attn.q_proj.weight"]).T
        q = q.reshape(sequence, heads, head_dim)
        if qk_norm:
            q = rmsnorm(
                q, array(vectors[f"{prefix}.self_attn.q_norm.weight"])
            )
        q = rope(q, positions, heads)
        k = normed @ array(matrices[f"{prefix}.self_attn.k_proj.weight"]).T
        k = k.reshape(sequence, kv_heads, head_dim)
        if qk_norm:
            k = rmsnorm(
                k, array(vectors[f"{prefix}.self_attn.k_norm.weight"])
            )
        k = rope(k, positions, kv_heads)
        v = (normed @ array(matrices[f"{prefix}.self_attn.v_proj.weight"]).T).reshape(
            sequence, kv_heads, head_dim
        )
        captures[f"layers.{layer}.q_rot"] = q
        captures[f"layers.{layer}.k_rot"] = k
        captures[f"layers.{layer}.v"] = v
        captures[f"layers.{layer}.k_cache"] = k
        captures[f"layers.{layer}.v_cache"] = v

        group = heads // kv_heads
        # [sequence, kv_heads, group, head_dim]
        q_grouped = q.reshape(sequence, kv_heads, group, head_dim)
        scores = mx.einsum("tkgd,skd->tkgs", q_grouped, k) / mx.sqrt(
            mx.array(head_dim, dtype=dtype)
        )
        scores = mx.where(mask[:, None, None, :] > 0, scores, -1e9)
        probabilities = mx.softmax(scores, axis=-1)
        head_outputs = mx.einsum("tkgs,skd->tkgd", probabilities, v)
        head_outputs = head_outputs.reshape(sequence, heads * head_dim)
        attn_out = head_outputs @ array(
            matrices[f"{prefix}.self_attn.o_proj.weight"]
        ).T
        captures[f"layers.{layer}.attn_out"] = attn_out
        h = h + attn_out
        captures[f"layers.{layer}.residual1"] = h

        ffn_norm = rmsnorm(
            h, array(vectors[f"{prefix}.post_attention_layernorm.weight"])
        )
        captures[f"layers.{layer}.ffn_norm"] = ffn_norm
        gate = ffn_norm @ array(matrices[f"{prefix}.mlp.gate_proj.weight"]).T
        up = ffn_norm @ array(matrices[f"{prefix}.mlp.up_proj.weight"]).T
        captures[f"layers.{layer}.gate"] = gate
        captures[f"layers.{layer}.up"] = up
        activated = (gate * mx.sigmoid(gate)) * up
        ffn_out = activated @ array(matrices[f"{prefix}.mlp.down_proj.weight"]).T
        captures[f"layers.{layer}.ffn_out"] = ffn_out
        h = h + ffn_out
        captures[f"layers.{layer}.residual2"] = h

    final = rmsnorm(h, array(vectors["model.norm.weight"]))
    captures["final_norm"] = final
    captures["logits"] = final @ embed.T
    converted = {}
    for key, value in captures.items():
        # MLX bfloat16 has no direct PEP 3118 numpy mapping; materialize as
        # float32 before readback.
        materialized = value.astype(mx.float32)
        mx.eval(materialized)
        converted[key] = np.asarray(materialized)
    return converted


def slice_values(stage, array_value, config, sequence):
    import numpy as np

    if stage.startswith("layers."):
        stage = stage.split(".", 2)[2]
    positions = sorted({0, sequence - 1})
    hidden_dims = list(range(min(8, config["hidden_size"])))
    head_dims = list(range(min(4, config["head_dim"])))
    intermediate_dims = list(range(min(8, config["intermediate_size"])))
    q_heads = list(range(min(2, config["num_attention_heads"])))
    kv_heads = list(range(config["num_key_value_heads"]))
    if stage == "logits":
        return array_value[-1].reshape(-1)
    if stage in ("embedding", "attn_out", "residual1", "residual2"):
        return array_value[np.ix_(positions, hidden_dims)].reshape(-1)
    if stage in ("attn_norm", "ffn_norm"):
        return array_value[np.ix_(positions, hidden_dims)].reshape(-1)
    if stage == "final_norm":
        return array_value[-1, hidden_dims]
    if stage in ("q_rot", "k_rot", "v"):
        heads = q_heads if stage == "q_rot" else kv_heads
        selected = array_value[positions][:, heads][:, :, head_dims]
        return selected.reshape(-1)
    if stage in ("gate", "up"):
        return array_value[np.ix_(positions, intermediate_dims)].reshape(-1)
    if stage == "ffn_out":
        return array_value[np.ix_(positions, hidden_dims)].reshape(-1)
    if stage in ("k_cache", "v_cache"):
        selected = array_value[positions][:, kv_heads][:, :, head_dims]
        return selected.reshape(-1)
    raise KeyError(stage)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--out", default=None)
    parser.add_argument(
        "--device", choices=("default", "cpu", "gpu"), default="cpu"
    )
    args = parser.parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    fixture_dir = repo_root / "fixtures" / "tiny-gqa"
    try:
        import mlx.core  # noqa: F401
        import numpy  # noqa: F401
    except ImportError as error:
        print(f"SKIP: MLX numerical check unavailable: {error}")
        return 77
    if args.device == "cpu":
        mlx.core.set_default_device(mlx.core.cpu)
    elif args.device == "gpu":
        mlx.core.set_default_device(mlx.core.gpu)
    manifest, tensors = load_fixture(fixture_dir)
    matrices, vectors = build_weights(manifest, tensors)
    captures_by_dtype = {
        dtype_name: {}
        for dtype_name in ("float32", "float16", "bfloat16")
    }
    records = manifest["oracle"]["prefill"]
    for dtype_name in ("float32", "float16", "bfloat16"):
        for record in records:
            captures_by_dtype[dtype_name][record["name"]] = run_mlx(
                manifest,
                matrices,
                vectors,
                record["token_ids"],
                record["positions"],
                dtype_name,
            )
    failures = []
    summary = {}
    config = manifest["config"]
    tolerances = manifest["oracle"]["tolerances"]
    for dtype_name in ("float32", "float16", "bfloat16"):
        dtype_summary = {"checks": 0, "max_ratio": 0.0, "worst": None}
        for record in records:
            captures = captures_by_dtype[dtype_name][record["name"]]
            sequence = len(record["token_ids"])
            for key in stage_keys(config):
                if key not in captures:
                    continue
                expected = record["stages"][key][dtype_name]
                actual = slice_values(
                    key, captures[key], config, sequence
                ).tolist()
                if len(actual) != len(expected):
                    failures.append(
                        f"{dtype_name} {record['name']} {key}: length "
                        f"{len(actual)} != {len(expected)}"
                    )
                    continue
                tolerance = tolerances[dtype_name][key]
                atol = tolerance["atol"]
                rtol = tolerance["rtol"]
                for index, (got, want) in enumerate(zip(actual, expected)):
                    bound = atol + rtol * abs(want)
                    ratio = abs(got - want) / bound if bound > 0 else 0.0
                    dtype_summary["checks"] += 1
                    if ratio > dtype_summary["max_ratio"]:
                        dtype_summary["max_ratio"] = ratio
                        dtype_summary["worst"] = [
                            record["name"],
                            key,
                            index,
                            got,
                            want,
                            bound,
                        ]
                    if ratio > 1.0 and len(failures) < 20:
                        failures.append(
                            f"{dtype_name} {record['name']} {key}[{index}]: "
                            f"got {got!r} expected {want!r} "
                            f"(atol={atol}, rtol={rtol})"
                        )
        summary[dtype_name] = dtype_summary
    result = {
        "status": "PASS" if not failures else "FAIL",
        "device": str(mlx.core.default_device()),
        "dtypes": summary,
        "failures": failures,
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    if args.out:
        Path(args.out).write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    if failures:
        for failure in failures:
            print(failure, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
