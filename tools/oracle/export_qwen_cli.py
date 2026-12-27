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

"""Export the pinned Qwen chat CLI reference receipt using MLX-LM offline.

The exporter writes a deterministic receipt for one rendered user prompt:
prompt IDs, generated IDs (including the terminal EOS or stop token), the
decoded output bytes, the finish reason and field hashes.  It also writes the
exact JSON input array to ``prompt-ids.json`` for byte-for-byte replay via the
installed CLI's ``--tokens`` option.  Snapshot files, raw prompts and full
arrays stay outside Git; only digests are reported on standard output.
"""

import argparse
import codecs
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import struct
import sys

from tools.convert.lock_model import verify_checkpoint
from tools.oracle.export_mlx_lm import (
    RECIPES,
    VERSIONS,
    checked_versions,
    read_json,
    run_case,
    sha256,
    tokenize_cases,
)

CONTEXT_CAP = 2048
RECEIPT_SCHEMA_VERSION = 1
FINISH_REASONS = ("max_tokens", "eos", "stop")
REQUIRED_FIELDS = (
    "schema_version",
    "profile",
    "model_revision",
    "identities",
    "template_arguments",
    "rendered_utf8_hex",
    "input_ids",
    "generated_ids",
    "terminal_token_id",
    "decoded_utf8_hex",
    "output_count",
    "output_byte_count",
    "finish_reason",
    "reference_stop_reason",
    "max_new_tokens",
    "eos_token_ids",
    "stop_strings",
    "forward_calls",
    "field_hashes",
)


# --- Locked detokenizer and stop matcher -----------------------------------


class LockedDetokenizer:
    """Thin validation wrapper around the locked MLX-LM streaming detokenizer.

    All rendered UTF-8 bytes, including leading-space trimming and U+FFFD
    finalization of incomplete trailing bytes, come from the locked reference
    detokenizer's ``add_token`` and ``finalize`` methods. ``piece_bytes``
    exposes the raw BPE byte sequence of one token for stop-timing checks only.
    """

    def __init__(self, tokenizer):
        from mlx_lm.tokenizer_utils import BPEStreamingDetokenizer

        BPEStreamingDetokenizer.make_byte_decoder()
        self._byte_decoder = BPEStreamingDetokenizer._byte_decoder
        self._tokenizer = tokenizer
        self._detokenizer = tokenizer.detokenizer
        self._detokenizer.reset()

    def _token_string(self, token_id):
        if type(token_id) is not int or token_id < 0:
            raise ValueError(f"invalid token ID {token_id!r}")
        token = self._tokenizer.convert_ids_to_tokens(token_id)
        if token is None or not isinstance(token, str) or token == "":
            raise ValueError(f"missing token ID {token_id}")
        return token

    def add_token(self, token_id):
        self._token_string(token_id)
        self._detokenizer.add_token(token_id)

    def piece_bytes(self, token_id):
        token = self._token_string(token_id)
        out = bytearray()
        for character in token:
            byte = self._byte_decoder.get(character)
            if byte is None:
                out.extend(character.encode("utf-8"))
            else:
                out.append(byte)
        return bytes(out)

    @property
    def last_segment(self):
        return self._detokenizer.last_segment

    def finalize(self):
        self._detokenizer.finalize()


class EagerStream:
    """Bounded eager renderer mirroring the C++ QwenStreamingDetokenizer.

    Emits decoded UTF-8 bytes as soon as they can no longer change, trimming
    one leading space and holding only an incomplete UTF-8 suffix until it
    completes or finalizes as U+FFFD. A raw NUL byte maps to the locked
    detokenizer's UTF-8 encoding of the byte-zero glyph (c4 80). Stop timing is
    checked against this logical byte stream while all emitted receipt bytes
    still come from the locked detokenizer above.
    """

    def __init__(self):
        self._decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self._leading_resolved = False

    def _trim(self, text):
        if not self._leading_resolved and text:
            self._leading_resolved = True
            if text[0] == " ":
                text = text[1:]
        return text.encode("utf-8")

    def add_piece(self, raw_bytes):
        converted = bytes(raw_bytes).replace(b"\x00", b"\xc4\x80")
        return self._trim(self._decoder.decode(converted, final=False))

    def finalize(self):
        return self._trim(self._decoder.decode(b"", final=True))


class StopMatcher:
    """Holds the longest suffix that could begin a stop string."""

    def __init__(self, stop_strings=()):
        stops = []
        for stop in stop_strings:
            if not isinstance(stop, str) or stop == "":
                raise ValueError("stream: empty stop string")
            stops.append(stop.encode("utf-8"))
        self._stops = stops
        self._buffer = b""
        self._matched_stop = False

    @property
    def matched_stop(self):
        return self._matched_stop

    def feed(self, data):
        if self._matched_stop:
            return b""
        self._buffer += bytes(data)
        match_start = None
        for stop in self._stops:
            position = self._buffer.find(stop)
            if position != -1 and (match_start is None or position < match_start):
                match_start = position
        if match_start is not None:
            self._matched_stop = True
            emitted = self._buffer[:match_start]
            self._buffer = b""
            return emitted
        keep = 0
        for stop in self._stops:
            max_len = min(len(self._buffer), len(stop))
            for length in range(max_len, keep, -1):
                if self._buffer[len(self._buffer) - length:] == stop[:length]:
                    keep = length
                    break
        emit_length = len(self._buffer) - keep
        emitted = self._buffer[:emit_length]
        self._buffer = self._buffer[emit_length:]
        return emitted

    def finish(self):
        emitted = self._buffer
        self._buffer = b""
        return emitted


def normalize_finish_reason(reason):
    """Map the reference schedule's ``length`` to the CLI's ``max_tokens``."""
    if reason is None or reason == "length":
        return "max_tokens"
    if reason in FINISH_REASONS:
        return reason
    raise ValueError(f"unknown finish reason {reason!r}")


# --- Receipt generation and validation ------------------------------------


def _le32_digest(ids):
    hasher = hashlib.sha256()
    for token in ids:
        if type(token) is not int or not 0 <= token < 2**32:
            raise ValueError(f"invalid token ID in digest input: {token!r}")
        hasher.update(struct.pack("<I", token))
    return hasher.hexdigest()


def _sha256_bytes(data):
    return hashlib.sha256(bytes(data)).hexdigest()


def _valid_utf8(data):
    try:
        bytes(data).decode("utf-8", "strict")
    except UnicodeDecodeError:
        return False
    return True


def prompt_ids_json_text(input_ids):
    return json.dumps(list(input_ids), separators=(",", ":")) + "\n"


def receipt_json_text(receipt):
    return json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n"


def render_cli_output(prompt_ids, max_new_tokens, cap, stop_ids, forward,
                      detokenizer_factory, stop_strings=()):
    """Generate one greedy reference stream and render it like the CLI.

    ``forward`` follows ``export_mlx_lm.run_case``. ``detokenizer_factory``
    returns a fresh object with the locked MLX-LM detokenizer interface
    (``add_token``, ``last_segment``, ``finalize`` and ``piece_bytes``). The
    terminal EOS token is retained in ``generated_ids`` exactly once but its
    bytes are hidden; a token completing a stop string is retained with only
    bytes before the stop emitted. Stop completion is checked against the
    bounded eager byte stream so a stop completed by a deferred standalone
    space ends on that token, and a stop completed while finalizing bytes
    reports ``stop`` instead of the output cap.
    """
    if not prompt_ids:
        raise ValueError("prompt must not be empty")
    if type(max_new_tokens) is not int or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a non-negative integer")
    if len(prompt_ids) + max(0, max_new_tokens - 1) > cap:
        raise ValueError("request exceeds the declared context or output limit")
    stop_ids = set(stop_ids)
    detokenizer = detokenizer_factory()
    decoder = StopMatcher(stop_strings)
    eager = EagerStream() if stop_strings else None
    eager_decoder = StopMatcher(stop_strings) if stop_strings else None
    output = bytearray()
    finalized = False

    def emit_segment():
        piece = detokenizer.last_segment
        if not isinstance(piece, str):
            raise ValueError("detokenizer last_segment must be a string")
        if piece:
            output.extend(decoder.feed(piece.encode("utf-8")))

    def flush_final():
        nonlocal finalized
        if finalized:
            return
        finalized = True
        detokenizer.finalize()
        emit_segment()

    def on_emit(token):
        if token in stop_ids:
            return "eos"
        detokenizer.add_token(token)
        emit_segment()
        if decoder.matched_stop:
            return "stop"
        if eager is not None:
            eager_out = eager.add_piece(detokenizer.piece_bytes(token))
            if eager_out:
                eager_decoder.feed(eager_out)
            if eager_decoder.matched_stop:
                # Locked detokenizer bytes up to the stop may still be
                # pending; finalize through the same stop cutter so only the
                # independently decoded prefix before the stop is retained.
                flush_final()
                if not decoder.matched_stop:
                    raise ValueError(
                        "eager stop does not match locked detokenizer bytes")
                return "stop"
        return None

    steps = run_case(prompt_ids, [len(prompt_ids)], max_new_tokens, cap,
                     stop_ids, forward, on_emit=on_emit)
    generated_ids = [step["emitted_token"] for step in steps]
    if any(token is None for token in generated_ids):
        raise ValueError("frontier step did not emit a token")
    reference_stop_reason = steps[-1]["stop_reason"] if steps else None
    finish_reason = normalize_finish_reason(reference_stop_reason)
    if not decoder.matched_stop:
        flush_final()
    if decoder.matched_stop:
        finish_reason = "stop"
    else:
        output.extend(decoder.finish())

    return {
        "history": list(prompt_ids) + generated_ids,
        "input_ids": list(prompt_ids),
        "generated_ids": generated_ids,
        "output_bytes": bytes(output),
        "decoded_utf8_hex": bytes(output).hex(),
        "output_count": len(generated_ids),
        "output_byte_count": len(output),
        "finish_reason": finish_reason,
        "reference_stop_reason": reference_stop_reason,
        "forward_calls": len(steps),
        "steps": steps,
    }


def field_hashes(result, rendered_utf8_hex):
    rendered = bytes.fromhex(rendered_utf8_hex)
    return {
        "rendered_utf8_sha256": _sha256_bytes(rendered),
        "input_ids_sha256": _le32_digest(result["input_ids"]),
        "generated_ids_sha256": _le32_digest(result["generated_ids"]),
        "decoded_utf8_sha256": _sha256_bytes(result["output_bytes"]),
    }


def make_cli_receipt(result, *, profile, model_revision, identities,
                     template_arguments, rendered_utf8_hex, max_new_tokens,
                     eos_token_ids, stop_strings=()):
    if profile not in RECIPES:
        raise ValueError(f"unknown pinned profile {profile!r}")
    rendered_utf8_hex = rendered_utf8_hex.lower()
    decoded_utf8_hex = result["decoded_utf8_hex"].lower()
    try:
        rendered = bytes.fromhex(rendered_utf8_hex)
        decoded = bytes.fromhex(decoded_utf8_hex)
    except ValueError as error:
        raise ValueError(f"invalid UTF-8 hex field: {error}") from error
    if not _valid_utf8(rendered):
        raise ValueError("rendered prompt is not valid UTF-8")
    if not _valid_utf8(decoded):
        raise ValueError("decoded output is not valid UTF-8")

    generated_ids = list(result["generated_ids"])
    if len(generated_ids) > max_new_tokens:
        raise ValueError("generated IDs exceed max_new_tokens")
    finish_reason = result["finish_reason"]
    if finish_reason == "max_tokens":
        if len(generated_ids) != max_new_tokens:
            raise ValueError("max_tokens finish requires exactly max_new_tokens IDs")
    elif finish_reason in ("eos", "stop"):
        if not generated_ids:
            raise ValueError("terminal finish requires at least one generated ID")
    else:
        raise ValueError(f"invalid finish reason {finish_reason!r}")
    if finish_reason == "eos" and generated_ids[-1] not in eos_token_ids:
        raise ValueError("EOS finish does not end on a configured EOS token")

    receipt = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "profile": profile,
        "model_revision": model_revision,
        "identities": dict(identities),
        "template_arguments": template_arguments,
        "rendered_utf8_hex": rendered_utf8_hex,
        "input_ids": list(result["input_ids"]),
        "generated_ids": generated_ids,
        "terminal_token_id": generated_ids[-1] if generated_ids else None,
        "decoded_utf8_hex": decoded_utf8_hex,
        "output_count": len(generated_ids),
        "output_byte_count": len(decoded),
        "finish_reason": finish_reason,
        "reference_stop_reason": result["reference_stop_reason"],
        "max_new_tokens": max_new_tokens,
        "eos_token_ids": sorted(eos_token_ids),
        "stop_strings": list(stop_strings),
        "forward_calls": result["forward_calls"],
        "field_hashes": field_hashes(result, rendered_utf8_hex),
    }
    validate_cli_receipt(receipt)
    return receipt


def validate_cli_receipt(receipt, *, lock_sha256=None, exporter_sha256=None,
                         model_revision=None, prompt_ids_json=None):
    """Reject stale, partial or internally inconsistent CLI receipts."""
    if not isinstance(receipt, dict):
        raise ValueError("receipt must be a JSON object")
    missing = [field for field in REQUIRED_FIELDS if field not in receipt]
    if missing:
        raise ValueError("partial receipt: missing " + ", ".join(sorted(missing)))
    if receipt["schema_version"] != RECEIPT_SCHEMA_VERSION:
        raise ValueError("unsupported receipt schema version")
    if receipt["profile"] not in RECIPES:
        raise ValueError("receipt names an unknown profile")
    if not isinstance(receipt["model_revision"], str) or not receipt["model_revision"]:
        raise ValueError("receipt model revision is missing")
    if not isinstance(receipt["identities"], dict):
        raise ValueError("receipt identities must be an object")
    for required_identity in ("lock_sha256", "exporter_sha256"):
        if not isinstance(receipt["identities"].get(required_identity), str) or not \
                receipt["identities"][required_identity]:
            raise ValueError(f"receipt missing identity {required_identity}")
    if lock_sha256 is not None and receipt["identities"]["lock_sha256"] != lock_sha256:
        raise ValueError("stale receipt: lock hash changed")
    if exporter_sha256 is not None and \
            receipt["identities"]["exporter_sha256"] != exporter_sha256:
        raise ValueError("stale receipt: exporter tool hash changed")
    if model_revision is not None and receipt["model_revision"] != model_revision:
        raise ValueError("stale receipt: model revision changed")

    input_ids = receipt["input_ids"]
    generated_ids = receipt["generated_ids"]
    eos_ids = receipt["eos_token_ids"]
    for label, ids in (("input_ids", input_ids), ("generated_ids", generated_ids),
                       ("eos_token_ids", eos_ids)):
        if not isinstance(ids, list) or any(type(token) is not int or token < 0
                                            for token in ids):
            raise ValueError(f"{label} must be a list of non-negative integers")
    if not input_ids:
        raise ValueError("input_ids must not be empty")
    max_new_tokens = receipt["max_new_tokens"]
    if type(max_new_tokens) is not int or max_new_tokens < 0:
        raise ValueError("invalid max_new_tokens")
    if receipt["finish_reason"] not in FINISH_REASONS:
        raise ValueError("invalid finish_reason")
    if len(generated_ids) > max_new_tokens:
        raise ValueError("generated_ids exceed max_new_tokens")
    if receipt["finish_reason"] == "max_tokens":
        if len(generated_ids) != max_new_tokens:
            raise ValueError("partial receipt: max_tokens count mismatch")
    elif not generated_ids:
        raise ValueError("terminal finish has no generated ID")
    if receipt["finish_reason"] == "eos" and generated_ids[-1] not in eos_ids:
        raise ValueError("EOS finish does not end on a configured EOS token")
    expected_terminal = generated_ids[-1] if generated_ids else None
    if receipt["terminal_token_id"] != expected_terminal:
        raise ValueError("terminal_token_id disagrees with generated_ids")
    if receipt["output_count"] != len(generated_ids):
        raise ValueError("output_count disagrees with generated_ids")
    expected_calls = 0 if max_new_tokens == 0 else len(generated_ids)
    if receipt["forward_calls"] != expected_calls:
        raise ValueError("extra or missing decode step in receipt")

    try:
        rendered = bytes.fromhex(receipt["rendered_utf8_hex"])
        decoded = bytes.fromhex(receipt["decoded_utf8_hex"])
    except (TypeError, ValueError) as error:
        raise ValueError(f"invalid hex field: {error}") from error
    if not _valid_utf8(rendered) or not _valid_utf8(decoded):
        raise ValueError("receipt hex fields are not valid UTF-8")
    if receipt["output_byte_count"] != len(decoded):
        raise ValueError("output_byte_count disagrees with decoded bytes")
    expected_hashes = {
        "rendered_utf8_sha256": _sha256_bytes(rendered),
        "input_ids_sha256": _le32_digest(input_ids),
        "generated_ids_sha256": _le32_digest(generated_ids),
        "decoded_utf8_sha256": _sha256_bytes(decoded),
    }
    hashes = receipt["field_hashes"]
    if not isinstance(hashes, dict):
        raise ValueError("field_hashes must be an object")
    for name, expected in expected_hashes.items():
        if hashes.get(name) != expected:
            raise ValueError(f"altered byte or field hash mismatch: {name}")
    if prompt_ids_json is not None:
        try:
            replayed = json.loads(prompt_ids_json)
        except (TypeError, ValueError) as error:
            raise ValueError(f"invalid prompt-ids.json: {error}") from error
        if replayed != input_ids:
            raise ValueError("prompt-ids.json does not match the receipt input IDs")
    return receipt


def collect_identities(lock_path, exporter_path, locker_path, requirements_path):
    return {
        "lock_sha256": sha256(Path(lock_path)),
        "exporter_sha256": sha256(Path(exporter_path)),
        "locker_sha256": sha256(Path(locker_path)),
        "requirements_sha256": sha256(Path(requirements_path)),
    }


def verify_cli_receipt_dir(out_dir, *, lock_path=None, exporter_path=None):
    out_dir = Path(out_dir)
    receipt_path = out_dir / "cli.json"
    prompt_ids_path = out_dir / "prompt-ids.json"
    if not receipt_path.is_file() or not prompt_ids_path.is_file():
        raise ValueError(f"partial receipt directory: {out_dir}")
    try:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"partial or corrupt receipt: {error}") from error
    prompt_ids_text = prompt_ids_path.read_text(encoding="utf-8")
    lock_sha = None
    model_revision = None
    if lock_path is not None:
        lock_sha = sha256(Path(lock_path))
        lock = read_json(Path(lock_path))
        model_revision = lock.get("revision", {}).get("resolved_commit")
    exporter_sha = sha256(Path(exporter_path)) if exporter_path is not None else None
    validate_cli_receipt(receipt, lock_sha256=lock_sha,
                         exporter_sha256=exporter_sha,
                         model_revision=model_revision,
                         prompt_ids_json=prompt_ids_text)
    return receipt


def write_cli_receipt(out_dir, receipt, input_ids, *, lock_path=None,
                      exporter_path=None):
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise ValueError(f"use a fresh output directory: {out_dir}")
    validate_cli_receipt(receipt, prompt_ids_json=prompt_ids_json_text(input_ids))
    out_dir.mkdir(parents=True, exist_ok=False)
    try:
        for name, text in (
            (".cli.json.tmp", receipt_json_text(receipt)),
            (".prompt-ids.json.tmp", prompt_ids_json_text(input_ids)),
        ):
            (out_dir / name).write_text(text, encoding="utf-8")
        os.replace(out_dir / ".prompt-ids.json.tmp", out_dir / "prompt-ids.json")
        os.replace(out_dir / ".cli.json.tmp", out_dir / "cli.json")
        verify_cli_receipt_dir(out_dir, lock_path=lock_path,
                               exporter_path=exporter_path)
    except Exception:
        shutil.rmtree(out_dir, ignore_errors=True)
        raise
    return receipt


def export(args):
    inputs = {
        "lock": Path(args.lock),
        "exporter": Path(__file__),
        "locker": Path(__file__).parent.parent / "convert/lock_model.py",
        "requirements": Path(__file__).with_name("requirements.lock"),
    }
    identities = collect_identities(
        inputs["lock"], inputs["exporter"], inputs["locker"], inputs["requirements"])
    lock = read_json(inputs["lock"])
    if lock.get("id") not in RECIPES:
        raise ValueError("a verified local Qwen snapshot lock is required")
    if type(args.max_new_tokens) is not int or args.max_new_tokens < 0:
        raise ValueError("--max-new-tokens must be a non-negative integer")
    root = Path(args.model_root).resolve(strict=True)
    verify_checkpoint(lock, root)
    config = read_json(root / "config.json")
    if config.get("model_type") != RECIPES[lock["id"]] or config.get("model_file") is not None:
        raise ValueError("expected a pinned built-in Qwen recipe")
    cap = args.context_cap
    if cap <= 0 or cap > int(config["max_position_embeddings"]):
        raise ValueError("context cap must fit inside the configured context")
    runtime = {"platform": platform.platform(), "python": platform.python_version(),
               "device": "gpu"}
    if sys.platform != "darwin" or platform.machine() != "arm64" or \
            runtime["python"] != "3.14.8":
        raise ValueError(f"expected pinned macOS ARM64 environment: {runtime}")
    runtime["wheels"] = checked_versions(inputs["requirements"])
    if any(runtime["wheels"].get(package) != version
           for package, version in VERSIONS.items()):
        raise ValueError("the wheel lock must pin the supported MLX and MLX-LM releases")

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import mlx.core as mx
    from mlx_lm.models.cache import KVCache, make_prompt_cache
    from mlx_lm.utils import load_config, load_model, load_tokenizer

    if not mx.metal.is_available():
        raise ValueError("the nominated Metal GPU is unavailable")
    mx.set_default_device(mx.gpu)
    mx.random.seed(20261130)

    stop_ids = load_config(root).get("eos_token_id")
    if isinstance(stop_ids, int):
        stop_ids = [stop_ids]
    tokenizer = load_tokenizer(
        root, {"trust_remote_code": False, "local_files_only": True}, stop_ids)
    effective_stops = sorted(tokenizer.eos_token_ids)
    if effective_stops != sorted(lock["tokenizer"]["ordered_stop_ids"]):
        raise ValueError("effective MLX-LM stop IDs differ from the tokenizer lock")

    profile = config["model_type"]
    enable_thinking = args.enable_thinking
    if profile == "qwen3":
        if enable_thinking is None:
            enable_thinking = False
        mode = "thinking" if enable_thinking else "non-thinking"
        template_section = lock["tokenizer"]["template"]
        variant = template_section.get("variants", {}).get(
            "thinking" if enable_thinking else "non-thinking")
        if variant is None:
            raise ValueError("qwen3 lock lacks a matching thinking variant")
        expected_arguments = variant
    else:
        if enable_thinking:
            raise ValueError("qwen2.5 has no thinking template variant")
        enable_thinking = False
        mode = "chat"
        expected_arguments = lock["tokenizer"]["template"]["arguments"]
    prompt_cases = {"text_cases": [{"id": "prompt", "mode": mode,
                                    "text": args.prompt}]}
    prompt_rows = tokenize_cases(tokenizer, prompt_cases, profile)
    if len(prompt_rows) != 1:
        raise ValueError("expected exactly one rendered prompt row")
    prompt_row = prompt_rows[0]
    if prompt_row["template_arguments"] != expected_arguments:
        raise ValueError("template arguments disagree with the tokenizer lock")
    input_ids = prompt_row["token_ids"]
    rendered_utf8_hex = prompt_row["rendered_utf8_hex"]
    if not input_ids:
        raise ValueError("rendered prompt produced no token IDs")
    if len(input_ids) + max(0, args.max_new_tokens - 1) > cap:
        raise ValueError("request exceeds the declared context or output limit")

    model, _ = load_model(root, strict=True)

    def create_dense_cache(target):
        cache = make_prompt_cache(target)
        if len(cache) != len(target.layers) or any(
                type(layer) is not KVCache for layer in cache):
            raise ValueError("expected one fresh dense KVCache per layer")
        return cache

    cache = create_dense_cache(model)

    def forward(ids, start, label, phase, frontier):
        tokens = mx.array([ids])
        logits = model(tokens, cache=cache)[0, -1]
        mx.eval(logits, [layer.state for layer in cache])
        mx.synchronize()
        if any(layer.offset != start + len(ids) for layer in cache):
            raise ValueError(f"{label}: cache offset differs from committed KV")
        if not bool(mx.isfinite(logits).all().item()):
            raise ValueError(f"{label}: nonfinite final logits")
        return int(mx.argmax(logits).item())

    result = render_cli_output(
        input_ids, args.max_new_tokens, cap, effective_stops, forward,
        lambda: LockedDetokenizer(tokenizer))

    verify_checkpoint(lock, root)
    for name, path in inputs.items():
        if sha256(path) != identities[f"{name}_sha256"]:
            raise ValueError(f"{name} changed during capture")

    receipt = make_cli_receipt(
        result,
        profile=lock["id"],
        model_revision=lock["revision"]["resolved_commit"],
        identities={
            **identities,
            "config_sha256": lock["digests"]["config_sha256"],
            "manifest_sha256": lock["digests"]["manifest_sha256"],
            "tokenizer_sha256": lock["tokenizer"]["digest"],
            "template_sha256": lock["tokenizer"]["template"]["sha256"],
        },
        template_arguments=prompt_row["template_arguments"],
        rendered_utf8_hex=rendered_utf8_hex,
        max_new_tokens=args.max_new_tokens,
        eos_token_ids=effective_stops,
        stop_strings=[],
    )
    write_cli_receipt(args.out, receipt, input_ids,
                      lock_path=inputs["lock"], exporter_path=inputs["exporter"])
    print(
        f"{lock['id']}: {len(input_ids)} prompt IDs, "
        f"{receipt['output_count']} generated IDs, "
        f"{receipt['output_byte_count']} output bytes, "
        f"finish={receipt['finish_reason']}, "
        f"input={receipt['field_hashes']['input_ids_sha256']}, "
        f"output={receipt['field_hashes']['decoded_utf8_sha256']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, required=True)
    parser.add_argument("--context-cap", type=int, default=CONTEXT_CAP)
    parser.add_argument("--enable-thinking", choices=("false", "true"),
                        default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.enable_thinking is not None:
        args.enable_thinking = args.enable_thinking == "true"
    try:
        export(args)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
