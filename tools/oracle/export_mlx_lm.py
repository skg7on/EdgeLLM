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

"""Export local dense reference fixtures using the pinned MLX-LM Qwen recipes."""

import argparse
from contextlib import ExitStack, contextmanager
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import sys
from unittest.mock import patch

from tools.convert.lock_model import digest_file, verify_checkpoint


RECIPES = {"qwen2.5-1.5b-instruct-4bit": "qwen2", "qwen3-4b-4bit": "qwen3"}
VERSIONS = {"mlx": "0.30.5", "mlx-lm": "0.30.6"}


def run_case(prompt, chunks, count, cap, stop_ids, forward, *, forced=(),
             on_emit=None):
    """Run a dense schedule while keeping the newly emitted token out of KV."""
    if not prompt or not chunks or any(n <= 0 for n in chunks) or sum(chunks) != len(prompt):
        raise ValueError("positive chunks must cover a nonempty prompt")
    if count < 0 or len(prompt) + max(0, count - 1) > cap:
        raise ValueError("request exceeds the declared context or output limit")
    if forced and len(forced) < count:
        raise ValueError("teacher-forced case lacks a token for each output")
    if count == 0:
        return []

    committed = 0
    history = list(prompt)
    records = []
    emitted_stop = None

    def submit(ids, label, phase, frontier):
        nonlocal committed, emitted_stop
        rank1 = forward(ids, committed, label, phase, frontier)
        positions = list(range(committed, committed + len(ids)))
        committed += len(ids)
        emitted = None
        if frontier:
            emitted = forced[len(history) - len(prompt)] if forced else rank1
            history.append(emitted)
            if on_emit is not None and emitted_stop is None:
                emitted_stop = on_emit(emitted)
                if emitted_stop is not None and emitted_stop not in ("stop", "eos"):
                    raise ValueError(f"invalid emission stop reason {emitted_stop!r}")
        records.append({
            "step": label, "phase": phase, "input_ids": list(ids),
            "query_positions": positions, "prompt_len": len(prompt),
            "committed_kv": committed, "history_len": len(history),
            "emitted": len(history) - len(prompt), "emitted_token": emitted,
            "oracle_top1": rank1, "frontier": frontier,
        })

    for index, size in enumerate(chunks):
        submit(prompt[committed:committed + size], f"prefill-{index}", "prefill",
               index == len(chunks) - 1)
    for index in range(count - 1):
        if history[-1] in stop_ids or emitted_stop is not None:
            break
        submit(history[-1:], f"decode-{index}", "decode", True)
    if history[-1] in stop_ids or emitted_stop == "eos":
        records[-1]["stop_reason"] = "eos"
    elif emitted_stop == "stop":
        records[-1]["stop_reason"] = "stop"
    else:
        records[-1]["stop_reason"] = "length"
    return records


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8")


def sha256(path):
    return digest_file(path)[0].removeprefix("sha256:")


def checked_versions(requirements):
    versions = {}
    for line in requirements.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        pin = line.split()[0]
        package, expected = pin.split("==", 1)
        try:
            actual = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError as error:
            raise ValueError(f"{package}: expected {expected}, package missing") from error
        if actual != expected:
            raise ValueError(f"{package}: expected {expected}, found {actual}")
        versions[package] = actual
    return versions


def validate_cases(spec, max_context):
    seed = spec.get("seed")
    cap = spec.get("context_cap")
    if (spec.get("schema_version") != 1 or type(seed) is not int or not 0 <= seed < 2**64
            or type(cap) is not int or not 0 < cap <= max_context):
        raise ValueError("unsupported oracle case schema, seed or context limit")

    def validate_ids(group):
        cases = spec.get(f"{group}_cases")
        if not isinstance(cases, list) or not cases:
            raise ValueError(f"{group} cases must be a nonempty list")
        seen = set()
        for case in cases:
            name = case.get("id") if isinstance(case, dict) else None
            if (not isinstance(name, str) or len(name) > 64
                    or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", name) or name in seen):
                raise ValueError(f"invalid or duplicate {group} case ID: {name!r}")
            seen.add(name)
        return seen

    text_ids = validate_ids("text")
    validate_ids("forward")
    raw_ids = set()
    for case in spec["text_cases"]:
        if (not isinstance(case.get("text"), str)
                or case.get("mode") not in ("raw", "chat", "thinking", "non-thinking")):
            raise ValueError(f"{case['id']}: invalid text or tokenizer mode")
        if case["mode"] in ("raw", "chat"):
            raw_ids.add(case["id"])
    if "capital" not in text_ids or "capital" not in raw_ids:
        raise ValueError("the context probe needs the capital prompt")
    for case in spec["forward_cases"]:
        if (not isinstance(case.get("text_case"), str) or case["text_case"] not in raw_ids
                or type(case.get("split")) is not bool
                or type(case.get("new_tokens")) is not int or not 0 < case["new_tokens"] <= cap
                or "forced" in case and not isinstance(case["forced"], str)):
            raise ValueError(f"{case['id']}: invalid forward schedule")


@contextmanager
def observe_calls(routes):
    """Observe selected upstream module inputs and outputs without replaying their math."""
    classes = {type(module) for module, _, _ in routes}
    observers = {id(module): (before, after) for module, before, after in routes}

    def attach(original):
        def call(module, *args, **kwargs):
            before, after = observers.get(id(module), (None, None))
            if before:
                before(args[0])
            output = original(module, *args, **kwargs)
            if after:
                after(output)
            return output
        return call

    # Capture inherited originals before patching any subclass.
    originals = {cls: cls.__call__ for cls in classes}
    with ExitStack() as stack:
        for cls, original in originals.items():
            stack.enter_context(patch.object(cls, "__call__", attach(original)))
        yield


class DenseCapture:
    def __init__(self, mx, np, model, create_cache, out, case, prompt_len):
        self.mx = mx
        self.np = np
        self.model = model
        self.cache = create_cache(model)
        self.plain_cache = create_cache(model)
        self.out = out
        self.case = case
        self.prompt_len = prompt_len
        self.selected_layers = sorted({0, len(model.layers) // 2, len(model.layers) - 1})
        self.entries = []

    def forward(self, ids, start, step, phase, frontier):
        mx = self.mx
        values = {}
        axes_hidden = ("B", "Q", "D")
        axes_cache = ("B", "Hkv", "K", "D")

        def record(layer, boundary, axes):
            def capture(array):
                key = (layer, boundary)
                if key in values:
                    raise ValueError(f"duplicate trace boundary {key}")
                values[key] = (array, axes)
            return capture

        decoder = self.model.model
        routes = [
            (decoder.embed_tokens, None, record(None, "embedding", axes_hidden)),
            (decoder.norm, None, record(None, "final_norm", axes_hidden)),
        ]
        for index in self.selected_layers:
            layer = self.model.layers[index]
            attn = layer.self_attn

            def observe_rope(edge, layer_index=index, q_heads=attn.n_heads):
                def save(array):
                    kind = "q" if array.shape[1] == q_heads else "k"
                    axis = "Hq" if kind == "q" else "Hkv"
                    record(layer_index, f"{kind}_{edge}_rope", ("B", axis, "Q", "D"))(array)
                return save

            routes.extend([
                (layer.input_layernorm, None, record(index, "attn_norm", axes_hidden)),
                (attn.rope, observe_rope("before"), observe_rope("after")),
                (attn.o_proj, record(index, "attn_before_o_proj", axes_hidden),
                 record(index, "attn_out", axes_hidden)),
                (layer.post_attention_layernorm, record(index, "residual1", axes_hidden),
                 record(index, "ffn_norm", axes_hidden)),
                (layer.mlp, None, record(index, "ffn_out", axes_hidden)),
                (layer, None, record(index, "residual2", axes_hidden)),
            ])

        tokens = mx.array([ids], dtype=mx.int32)
        with observe_calls(routes):
            traced = self.model(tokens, cache=self.cache)[0, -1]
        plain = self.model(tokens, cache=self.plain_cache)[0, -1]
        committed = start + len(ids)
        equal = [mx.array_equal(traced, plain)]
        for index, (observed, unobserved) in enumerate(zip(self.cache, self.plain_cache, strict=True)):
            if observed.offset != committed or unobserved.offset != committed:
                raise ValueError(f"layer {index}: cache offset differs from {committed}")
            for boundary, lhs, rhs in zip(("k_cache", "v_cache"), observed.state,
                                           unobserved.state, strict=True):
                if lhs.shape[2] != committed or lhs.dtype != rhs.dtype:
                    raise ValueError(f"layer {index}: invalid committed {boundary} extent/dtype")
                equal.append(mx.array_equal(lhs, rhs))
                if index in self.selected_layers:
                    record(index, boundary, axes_cache)(lhs)
        if len(values) != 2 + 13 * len(self.selected_layers):
            raise ValueError(f"{self.case}/{step}: incomplete trace ({len(values)} boundaries)")
        record(None, "logits", ("Vocab",))(traced)

        selected = []
        for (layer, boundary), (array, axes) in values.items():
            indices = [self.select(axis, extent, committed)
                       for axis, extent in zip(axes, array.shape, strict=True)]
            sliced = array
            for axis, pick in enumerate(indices):
                if pick is not None:
                    sliced = mx.take(sliced, mx.array(pick), axis=axis)
            selected.append((layer, boundary, array, axes, indices, sliced.astype(mx.float32)))

        mx.eval(equal, [item[-1] for item in selected])
        mx.synchronize()
        if not all(item.item() for item in equal):
            raise ValueError(f"{self.case}/{step}: traced forward changed logits or valid cache")
        rank1 = None
        for layer, boundary, array, axes, indices, sliced in selected:
            wire = self.np.asarray(sliced, dtype="<f4", order="C")
            if not self.np.isfinite(wire).all():
                raise ValueError(f"{self.case}/{step}/{layer}/{boundary}: nonfinite output")
            payload = Path("arrays") / self.case / step / f"{layer}-{boundary}.f32"
            path = self.out / payload
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(wire.tobytes())
            self.entries.append({
                "case": self.case, "step": step, "layer": layer, "boundary": boundary,
                "reference_dtype": str(array.dtype).removeprefix("mlx.core."),
                "axes": list(axes), "shape": list(wire.shape),
                "source_shape": list(array.shape), "indices": indices,
                "wire_dtype": "float32_le",
                "payload": payload.as_posix(), "sha256": sha256(path),
            })
            if boundary == "logits":
                rank1 = int(wire.argmax())
        return rank1

    def select(self, axis, extent, committed):
        if axis == "Vocab":
            return None
        if axis == "K":
            return sorted({0, min(self.prompt_len, committed) - 1, committed - 1})
        if axis == "D":
            return sorted({0, min(1, extent - 1), extent // 2, extent - 1})
        return sorted({0, extent - 1})


def tokenize_cases(tokenizer, spec, profile):
    rows = []
    for case in spec["text_cases"]:
        text = case["text"]
        options = {}
        if case["mode"] == "raw":
            ids = tokenizer.encode(text, add_special_tokens=False)
            rendered = text
        else:
            if case["mode"] not in {"chat", "thinking", "non-thinking"}:
                raise ValueError(f"unknown text mode: {case['mode']}")
            if case["mode"] != "chat" and profile != "qwen3":
                continue
            if profile == "qwen3":
                options["enable_thinking"] = case["mode"] == "thinking"
            options["add_generation_prompt"] = True
            messages = [{"role": "user", "content": text}]
            rendered = tokenizer.apply_chat_template(messages, tokenize=False, **options)
            ids = tokenizer.encode(rendered, add_special_tokens=False)
            direct = tokenizer.apply_chat_template(messages, tokenize=True, **options)
            if isinstance(direct, dict) or hasattr(direct, "input_ids"):
                direct = direct["input_ids"]
            if list(direct) != list(ids):
                raise ValueError(f"{case['id']}: rendering and direct encoding disagree")
        detokenizer = tokenizer.detokenizer
        detokenizer.reset()
        segments = []
        for token in ids:
            detokenizer.add_token(token)
            segments.append(detokenizer.last_segment.encode("utf-8").hex())
        detokenizer.finalize()
        segments.append(detokenizer.last_segment.encode("utf-8").hex())
        rows.append({
            "id": case["id"], "mode": case["mode"], "text_utf8_hex": text.encode().hex(),
            "rendered_utf8_hex": rendered.encode().hex(), "token_ids": list(ids),
            "template_arguments": options, "add_special_tokens_on_encode": False,
            "decoded_utf8_hex": tokenizer.decode(ids).encode().hex(),
            "stream_segments_utf8_hex": segments,
        })
    return rows


def check_affine_layout(mx):
    words = [0x76543210, 0xFEDCBA98, *([0] * 6), 0x76543210, *([0] * 7)]
    indices = [0, 1, 7, 8, 15, 63, 64, 71, 127]
    dense = mx.dequantize(mx.array([words], dtype=mx.uint32), mx.array([[0.0625, 0.125]]),
                          mx.array([[-0.5, 0.25]]), group_size=64, bits=4, mode="affine")
    observed = mx.take(dense[0], mx.array(indices))
    mx.eval(observed)
    mx.synchronize()
    values = observed.tolist()
    if values != [-0.5, -0.4375, -0.0625, 0.0, 0.4375, -0.5, 0.25, 1.125, 0.25]:
        raise ValueError("MLX affine dequantization disagrees with packed-word and group sentinels")
    return {"bits": 4, "group_size": 64, "word_dtype": "uint32", "pack_order": "low-nibble-first",
            "indices": indices, "values": values}


def probe_context(model, create_cache, mx, ids, cap):
    def forward(tokens, start, *_):
        output = model(mx.array([tokens]), cache=cache)[0, -1]
        mx.eval(output, [layer.state for layer in cache])
        mx.synchronize()
        if any(layer.offset != start + len(tokens) for layer in cache):
            raise ValueError("context probe has an incorrect committed KV length")
        return mx.argmax(output).item()

    cache = create_cache(model)
    repeated = (ids * ((cap + len(ids) - 1) // len(ids)))[:cap]
    chunks = [128] * (cap // 128)
    if cap % 128:
        chunks.append(cap % 128)
    result = run_case(repeated, chunks, 1, cap, [], forward)
    try:
        run_case(repeated, chunks, 2, cap, [], forward)
    except ValueError as error:
        if "context" not in str(error):
            raise
    else:
        raise ValueError("over-cap input was admitted")
    return {"admitted_prompt": cap, "admitted_new_tokens": 1,
            "committed_kv": result[-1]["committed_kv"], "rejected_new_tokens_at_cap": 2,
            "prefill_chunks": chunks}


def export(args):
    requirements = Path(__file__).with_name("requirements.lock")
    inputs = {"lock": args.lock, "cases": args.cases, "requirements": requirements,
              "exporter": Path(__file__), "locker": Path(__file__).parent.parent / "convert/lock_model.py"}
    identities = {f"{name}_sha256": sha256(path) for name, path in inputs.items()}
    lock = read_json(args.lock)
    if lock.get("id") not in RECIPES:
        raise ValueError("a verified local Qwen snapshot lock is required")
    root = args.model_root.resolve(strict=True)
    verify_checkpoint(lock, root)
    config = read_json(root / "config.json")
    if config.get("model_type") != RECIPES[lock["id"]] or config.get("model_file") is not None:
        raise ValueError("expected a pinned built-in Qwen recipe")
    cases = read_json(args.cases)
    validate_cases(cases, config["max_position_embeddings"])
    cap = cases["context_cap"]
    if args.out.exists():
        raise ValueError(f"use a fresh output directory: {args.out}")
    runtime = {"platform": platform.platform(), "python": platform.python_version(), "device": "gpu"}
    if sys.platform != "darwin" or platform.machine() != "arm64" or runtime["python"] != "3.14.8":
        raise ValueError(f"expected pinned macOS ARM64 environment: {runtime}")
    runtime["wheels"] = checked_versions(requirements)
    if any(runtime["wheels"].get(package) != version for package, version in VERSIONS.items()):
        raise ValueError("the wheel lock must pin the supported MLX and MLX-LM releases")

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import mlx.core as mx
    import numpy as np
    from mlx_lm.models.cache import KVCache, make_prompt_cache
    from mlx_lm.utils import load_config, load_model, load_tokenizer

    if not mx.metal.is_available():
        raise ValueError("the nominated Metal GPU is unavailable")
    mx.set_default_device(mx.gpu)
    mx.random.seed(cases["seed"])

    stop_ids = load_config(root).get("eos_token_id")
    if isinstance(stop_ids, int):
        stop_ids = [stop_ids]
    tokenizer = load_tokenizer(root, {"trust_remote_code": False, "local_files_only": True}, stop_ids)
    effective_stops = sorted(tokenizer.eos_token_ids)
    if effective_stops != sorted(lock["tokenizer"]["ordered_stop_ids"]):
        raise ValueError("effective MLX-LM stop IDs differ from the tokenizer lock")
    text_cases = tokenize_cases(tokenizer, cases, config["model_type"])
    by_id = {case["id"]: case["token_ids"] for case in text_cases}
    affine_layout = check_affine_layout(mx)
    model, _ = load_model(root, strict=True)

    def create_cache(model):
        cache = make_prompt_cache(model)
        if len(cache) != len(model.layers) or any(type(layer) is not KVCache for layer in cache):
            raise ValueError("expected one dense KVCache per layer")
        return cache

    args.out.mkdir(parents=True, exist_ok=False)
    all_steps = []
    arrays = []
    for case in cases["forward_cases"]:
        ids = by_id[case["text_case"]]
        chunks = [2, 2, len(ids) - 4] if case["split"] else [len(ids)]
        forced = tokenizer.encode(case["forced"], add_special_tokens=False) if "forced" in case else []
        capture = DenseCapture(mx, np, model, create_cache, args.out, case["id"], len(ids))
        steps = run_case(ids, chunks, case["new_tokens"], cap, effective_stops,
                         capture.forward, forced=forced)
        all_steps.extend({"case": case["id"], "teacher_forced": bool(forced), **step} for step in steps)
        arrays.extend(capture.entries)
    context = probe_context(model, create_cache, mx, by_id["capital"], cap)
    verify_checkpoint(lock, root)
    for name, path in inputs.items():
        if sha256(path) != identities[f"{name}_sha256"]:
            raise ValueError(f"{name} changed during capture")
    receipt = {
        "schema_version": 1, "profile": lock["id"],
        "identities": {**identities, "components": lock["digests"]},
        "runtime": runtime, "text_cases": text_cases, "steps": all_steps, "arrays": arrays,
        "context": context, "affine_layout": affine_layout, "stop_policy": {
            "model_config_ids": config.get("eos_token_id"), "loader_ids": stop_ids,
            "effective_ids": effective_stops,
        },
    }
    write_json(args.out / "fixture.json", receipt)
    print(f"{lock['id']}: {len(text_cases)} text cases, {len(all_steps)} forward steps, "
          f"{len(arrays)} checked arrays, {context['committed_kv']}-token cap")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    try:
        export(parser.parse_args())
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
