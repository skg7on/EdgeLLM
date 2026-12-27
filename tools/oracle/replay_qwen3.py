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

"""Export and compare the pinned Qwen3 greedy replay reference (M1.10).

The replay descriptor freezes the historical M1.07 repeated-ID input, its
explicit chunk schedule, selection semantics and identities.  This tool drives
the offline MLX-LM Qwen3 model with those exact recorded inputs and writes the
per-step reference history, selected IDs, top candidates, exact BF16 scores and
selected logit arrays.  It never loads a prompt or tokenizer from the network.
"""

import argparse
from array import array
import hashlib
import json
import os
from pathlib import Path
import platform
import struct
import sys

from tools.convert.lock_model import verify_checkpoint
from tools.oracle.export_mlx_lm import (
    VERSIONS,
    checked_versions,
    read_json,
    sha256,
    write_json,
)

CASE_SCHEMA = "edgellm.qwen3-replay-case/1"
REFERENCE_SCHEMA = "edgellm.qwen3-replay-reference/1"
PROFILE = "qwen3-4b-4bit"
CANDIDATE_COUNT = 8


def _le32_digest(ids):
    hasher = hashlib.sha256()
    for token in ids:
        if type(token) is not int or not 0 <= token < 2**32:
            raise ValueError(f"invalid token ID {token!r}")
        hasher.update(struct.pack("<I", token))
    return hasher.hexdigest()


def _f32_bytes(values):
    packed = array("f", values)
    if sys.byteorder != "little":
        packed.byteswap()
    return packed.tobytes()


def _write_f32(path, values):
    data = _f32_bytes(values)
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def _read_f32(path, expected_count):
    data = Path(path).read_bytes()
    if len(data) != expected_count * 4:
        raise ValueError(f"selected logit array length mismatch: {path}")
    values = array("f")
    values.frombytes(data)
    if sys.byteorder != "little":
        values.byteswap()
    return list(values)


def derive_prompt(case):
    prompt = case.get("prompt")
    if not isinstance(prompt, dict):
        raise ValueError("replay case prompt must be an object")
    if set(prompt) == {"repeat_token", "count"}:
        token = prompt["repeat_token"]
        count = prompt["count"]
        if type(token) is not int or token < 0 or type(count) is not int or count <= 0:
            raise ValueError("invalid repeated prompt definition")
        ids = [token] * count
    elif set(prompt) == {"tokens"}:
        ids = list(prompt["tokens"])
        if not ids or any(type(t) is not int or t < 0 for t in ids):
            raise ValueError("invalid explicit prompt IDs")
    else:
        raise ValueError("unsupported replay prompt definition")
    return ids


def validate_case(case, lock_path, lock):
    if not isinstance(case, dict) or case.get("schema") != CASE_SCHEMA:
        raise ValueError("unsupported replay case schema")
    if case.get("profile") != PROFILE or lock.get("id") != PROFILE:
        raise ValueError("replay profile does not match the locked Qwen3 recipe")
    if case.get("lock_sha256") != sha256(Path(lock_path)):
        raise ValueError("replay case lock digest is stale")
    if case.get("model_revision") != lock.get("revision", {}).get("resolved_commit"):
        raise ValueError("replay case model revision is stale")
    raw_config = [entry["sha256"] for entry in lock.get("files", [])
                  if entry.get("path") == "config.json"]
    if case.get("config_sha256") not in raw_config or len(raw_config) != 1:
        raise ValueError("replay case config identity disagrees with the lock")
    if case.get("selection") != "logprobs":
        raise ValueError("replay case selection semantics must be logprobs")
    if case.get("cache_dtype") != "bfloat16":
        raise ValueError("replay case cache dtype must be bfloat16")
    prompt = derive_prompt(case)
    if case.get("prompt_count") != len(prompt):
        raise ValueError("replay case prompt_count disagrees with the prompt")
    if case.get("input_ids_sha256") != _le32_digest(prompt):
        raise ValueError("replay case input digest disagrees with the prompt")
    chunks = case.get("chunk_sizes")
    if (not isinstance(chunks, list) or not chunks
            or any(type(size) is not int or size <= 0 for size in chunks)
            or sum(chunks) != len(prompt)):
        raise ValueError("replay case chunks must positively cover the prompt")
    output_count = case.get("output_count")
    decode_count = case.get("decode_count")
    if type(output_count) is not int or output_count <= 0:
        raise ValueError("replay case output_count must be positive")
    if type(decode_count) is not int or decode_count != output_count - 1:
        raise ValueError("replay case decode_count disagrees with output_count")
    return prompt, chunks


def _summarize_scores(scores, mlx_argmax):
    order = sorted(range(len(scores)), key=lambda index: (-scores[index], index))
    best = scores[order[0]]
    tied = [{"id": index, "score": scores[index]}
            for index in order if scores[index] == best]
    top = [{"id": index, "score": scores[index]}
           for index in order[:CANDIDATE_COUNT]]
    margin = scores[order[0]] - scores[order[1]] if len(order) > 1 else None
    return {
        "argmax": order[0],
        "argmax_tie_rule": "lowest_id",
        "candidates": top,
        "margin": margin,
        "tied_max": tied,
        "mlx_argmax": mlx_argmax,
    }


def _score_row(mx, logits):
    raw_f32 = logits.astype(mx.float32)
    selection = logits - mx.logsumexp(logits, keepdims=True)
    selection_f32 = selection.astype(mx.float32)
    raw_argmax = int(mx.argmax(logits).item())
    selection_argmax = int(mx.argmax(selection).item())
    mx.eval(raw_f32, selection_f32)
    mx.synchronize()
    return (raw_f32.tolist(), selection_f32.tolist(), raw_argmax,
            selection_argmax)


def export(args):
    lock_path = Path(args.lock)
    lock = read_json(lock_path)
    case = read_json(Path(args.case))
    prompt, chunks = validate_case(case, lock_path, lock)
    root = Path(args.model_root).resolve(strict=True)
    verify_checkpoint(lock, root)
    config = read_json(root / "config.json")
    if config.get("model_type") != "qwen3" or config.get("model_file") is not None:
        raise ValueError("expected the pinned built-in Qwen3 recipe")
    if len(prompt) + max(0, case["output_count"] - 1) > 2048:
        raise ValueError("replay case exceeds the 2,048-position qualification cap")
    runtime = {"platform": platform.platform(), "python": platform.python_version(),
               "device": "gpu"}
    if sys.platform != "darwin" or platform.machine() != "arm64" or \
            runtime["python"] != "3.14.8":
        raise ValueError(f"expected pinned macOS ARM64 environment: {runtime}")
    requirements = Path(__file__).with_name("requirements.lock")
    runtime["wheels"] = checked_versions(requirements)
    if any(runtime["wheels"].get(package) != version
           for package, version in VERSIONS.items()):
        raise ValueError("the wheel lock must pin the supported MLX and MLX-LM releases")

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import mlx.core as mx
    from mlx_lm.models.cache import KVCache, make_prompt_cache
    from mlx_lm.utils import load_model

    if not mx.metal.is_available():
        raise ValueError("the nominated Metal GPU is unavailable")
    mx.set_default_device(mx.gpu)
    out_dir = Path(args.out)
    if out_dir.exists():
        raise ValueError(f"use a fresh output directory: {out_dir}")
    out_dir.mkdir(parents=True)

    model, _ = load_model(root, strict=True)
    cache = make_prompt_cache(model)
    if len(cache) != len(model.layers) or any(
            type(layer) is not KVCache for layer in cache):
        raise ValueError("expected one fresh dense KVCache per layer")

    prompt_count = len(prompt)
    steps = []
    prefill_calls = []
    offset = 0

    def forward(ids, call_index, phase, frontier):
        nonlocal offset
        logits = model(mx.array([ids]), cache=cache)[0, -1]
        mx.eval(logits, [layer.state for layer in cache])
        mx.synchronize()
        if any(layer.offset != offset + len(ids) for layer in cache):
            raise ValueError("cache offset differs from committed KV")
        raw_f32, selection_f32, raw_argmax, selection_argmax = _score_row(mx, logits)
        call = {
            "call_index": call_index,
            "phase": phase,
            "frontier": frontier,
            "input_ids": list(ids),
            "prior_kv": offset,
            "query_count": len(ids),
            "query_positions": list(range(offset, offset + len(ids))),
            "committed_kv": offset + len(ids),
        }
        offset += len(ids)
        return call, raw_f32, selection_f32, raw_argmax, selection_argmax

    call_index = 0
    logits_cache = None
    for chunk_index, size in enumerate(chunks):
        ids = prompt[offset:offset + size]
        frontier = chunk_index == len(chunks) - 1
        call, raw, selection, raw_argmax, selection_argmax = forward(
            ids, call_index, "prefill", frontier)
        call_index += 1
        if not frontier:
            prefill_calls.append(call)
            continue
        logits_cache = (call, raw, selection, raw_argmax, selection_argmax)

    cache_dtype = None
    keys = cache[0].keys
    if keys is not None:
        first_keys = keys[0] if isinstance(keys, (list, tuple)) else keys
        for name, dtype in (("float16", mx.float16), ("bfloat16", mx.bfloat16),
                            ("float32", mx.float32)):
            if first_keys.dtype == dtype:
                cache_dtype = name
    if cache_dtype != case["cache_dtype"]:
        raise ValueError(f"reference cache dtype {cache_dtype} disagrees with case")

    history = list(prompt)
    generated = []
    j = 0
    while True:
        if j == 0:
            call, raw, selection, raw_argmax, selection_argmax = logits_cache
        else:
            token = generated[j - 1]
            call, raw, selection, raw_argmax, selection_argmax = forward(
                [token], call_index, "decode", True)
            call_index += 1
        raw_summary = _summarize_scores(raw, raw_argmax)
        selection_summary = _summarize_scores(selection, selection_argmax)
        selected = selection_summary["argmax"]
        if selected != selection_argmax:
            raise ValueError("selection tie rule disagrees with MLX argmax")
        selected_id = int(selected)
        raw_name = f"step-{j:03d}-raw.f32"
        selection_name = f"step-{j:03d}-selection.f32"
        raw_sha = _write_f32(out_dir / raw_name, raw)
        selection_sha = _write_f32(out_dir / selection_name, selection)
        generated.append(selected_id)
        history.append(selected_id)
        steps.append({
            "j": j,
            "phase": call["phase"],
            "call_index": call["call_index"],
            "query_positions": call["query_positions"],
            "input_ids": call["input_ids"],
            "prior_kv": call["prior_kv"],
            "new_kv_length": call["committed_kv"],
            "committed_kv": call["committed_kv"],
            "history_len": len(history),
            "emitted": len(generated),
            "cache_dtype": cache_dtype,
            "selected_id": selected_id,
            "raw": raw_summary,
            "selection": selection_summary,
            "raw_logits_file": raw_name,
            "raw_logits_sha256": raw_sha,
            "selection_logits_file": selection_name,
            "selection_logits_sha256": selection_sha,
            "logits_count": len(raw),
        })
        j += 1
        if j >= case["output_count"]:
            break
        if selected_id == 151645:
            raise ValueError("replay reference reached EOS inside the output count")

    verify_checkpoint(lock, root)
    reference = {
        "schema": REFERENCE_SCHEMA,
        "profile": PROFILE,
        "lock_sha256": case["lock_sha256"],
        "model_revision": case["model_revision"],
        "config_sha256": case["config_sha256"],
        "input_ids_sha256": case["input_ids_sha256"],
        "prompt_count": prompt_count,
        "output_count": case["output_count"],
        "decode_count": case["decode_count"],
        "chunk_sizes": chunks,
        "cache_dtype": cache_dtype,
        "selection": case["selection"],
        "runtime": runtime,
        "prefill_calls": prefill_calls,
        "steps": steps,
        "generated_ids": generated,
        "history": history,
        "finish_reason": "eos" if generated and generated[-1] == 151645 else "max_tokens",
        "identity": {
            "lock_sha256": sha256(lock_path),
            "locker_sha256": sha256(Path(__file__).parent.parent
                                    / "convert/lock_model.py"),
            "exporter_sha256": sha256(Path(__file__).resolve()),
            "requirements_sha256": sha256(requirements),
        },
    }
    write_json(out_dir / "reference.json", reference)
    print(f"qwen3 replay: {prompt_count} prompt IDs, {len(generated)} selected IDs, "
          f"chunks={chunks}, cache={cache_dtype}, ids={generated}, "
          f"first_divergence_input={case['input_ids_sha256'][:12]}")
    return reference


def compare_replays(expected, actual, *, score_digits=4):
    """Compare a native replay result to the reference before judging matches."""
    for field in ("profile", "input_ids_sha256"):
        if expected.get(field) != actual.get(field):
            raise ValueError(f"replay {field} mismatch before comparison")
    expected_steps = expected.get("steps")
    actual_steps = actual.get("steps")
    if not isinstance(expected_steps, list) or not isinstance(actual_steps, list):
        raise ValueError("replay steps are missing")
    if len(expected_steps) != len(actual_steps):
        raise ValueError("replay output length mismatch before comparison")
    for index, (want, got) in enumerate(zip(expected_steps, actual_steps)):
        if want.get("j") != index or got.get("j") != index:
            raise ValueError("replay step index mismatch before comparison")
        if want.get("selected_id") != got.get("selected_id"):
            raise ValueError(
                f"first mismatch at output index {index}: expected "
                f"{want.get('selected_id')} actual {got.get('selected_id')}")
        want_candidates = want.get("candidates", want.get("raw", {}).get("candidates"))
        got_candidates = got.get("candidates", got.get("raw", {}).get("candidates"))
        if not isinstance(want_candidates, list) or not isinstance(got_candidates, list):
            raise ValueError("replay candidates are missing")
        if not want_candidates or not got_candidates:
            raise ValueError(
                f"replay candidate lists must be nonempty at output index {index}")
        if len(want_candidates) != len(got_candidates):
            raise ValueError(
                f"replay candidate count mismatch before comparison at output "
                f"index {index}: expected {len(want_candidates)} "
                f"actual {len(got_candidates)}")
        for rank, (wc, gc) in enumerate(zip(want_candidates, got_candidates)):
            if round(wc["score"], score_digits) == round(gc["score"], score_digits):
                if wc["id"] != gc["id"]:
                    raise ValueError(
                        f"equal rounded scores with unequal IDs at output index "
                        f"{index} rank {rank}: expected {wc['id']} actual {gc['id']}")
            elif wc["id"] != gc["id"] or wc["score"] != gc["score"]:
                raise ValueError(
                    f"candidate mismatch at output index {index} rank {rank}: "
                    f"expected {wc} actual {gc}")
        if want.get("phase") is not None and want.get("phase") != got.get("phase"):
            raise ValueError(f"replay phase mismatch at output index {index}")
    return True


def cross_check_case(case, lock_path, lock):
    """Validate replay descriptor content without loading model weights."""
    prompt, chunks = validate_case(case, lock_path, lock)
    return {
        "prompt_ids": len(prompt),
        "chunks": chunks,
        "output_count": case["output_count"],
        "input_ids_sha256": case["input_ids_sha256"],
    }


def validate_reference(reference, case, lock_path, lock):
    if not isinstance(reference, dict) or reference.get("schema") != REFERENCE_SCHEMA:
        raise ValueError("unsupported replay reference schema")
    for field in ("profile", "lock_sha256", "model_revision",
                  "config_sha256", "input_ids_sha256"):
        if reference.get(field) != case.get(field):
            raise ValueError(f"replay reference {field} disagrees with the case")
    steps = reference.get("steps")
    if not isinstance(steps, list) or len(steps) != case["output_count"]:
        raise ValueError("replay reference is incomplete")
    for index, step in enumerate(steps):
        if step.get("j") != index:
            raise ValueError("replay reference step indices are incomplete")
    return reference


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        export(args)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
