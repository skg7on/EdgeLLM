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

"""Freeze and verify oracle fixture tolerances using only the standard library."""

import argparse
from array import array
from dataclasses import dataclass
import hashlib
import heapq
from itertools import zip_longest
import json
import math
from pathlib import Path, PurePosixPath
import re
import sys
import tempfile


FLOORS = {
    "float32": (1e-6, 1e-5),
    "float16": (1e-4, 1e-3),
    "bfloat16": (5e-4, 8e-3),
}
DISPERSION_MULTIPLIER = 4
RELATIVE_DENOMINATOR_FLOOR = 1e-12
COORDINATE_FIELDS = ("case", "step", "layer", "boundary")
FRONTIER_PHASES = ("prefill", "decode")
REAL_PROFILES = {
    "qwen2.5-1.5b-instruct-4bit": ((0, 14, 27), 1536, 12, 2),
    "qwen3-4b-4bit": ((0, 18, 35), 2560, 32, 8),
}
REAL_LAYER_HIDDEN = (
    "attn_norm", "attn_before_o_proj", "attn_out", "residual1",
    "ffn_norm", "ffn_out", "residual2",
)
REAL_IDENTITY_DIGESTS = ("lock_sha256", "cases_sha256", "requirements_sha256", "exporter_sha256")


class QualificationError(ValueError):
    def __init__(self, code, field, message, *, profile=None, entry=None, index=None,
                 artifact="fixture.json", **details):
        entry = entry or {}
        self.diagnostic = {
            "code": code, "artifact": artifact, "field": field, "message": message,
            "profile": profile, **{key: entry.get(key) for key in COORDINATE_FIELDS},
            "reference_dtype": entry.get("reference_dtype"), "index": index, **details,
        }
        super().__init__(f"{code}: {artifact}#{field}: {message}")


def read_json(path, artifact):
    def unique_keys(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate object key")
        return result

    def finite_float(text):
        value = float(text)
        if not math.isfinite(value):
            raise ValueError("nonfinite JSON number")
        return value

    try:
        raw = path.read_bytes()
        result = json.loads(raw, object_pairs_hook=unique_keys, parse_float=finite_float,
                            parse_constant=finite_float)
    except OSError as error:
        raise QualificationError("MISSING_ARTIFACT", "file", "unable to read input",
                                 artifact=artifact) from error
    except ValueError as error:
        raise QualificationError("INVALID_JSON", "file", "expected a valid JSON document",
                                 artifact=artifact) from error
    return result, hashlib.sha256(raw).hexdigest()


def receipt_difference(reference, candidate, field):
    """Find the first exact mismatch, including JSON types and ordered lists."""
    if type(reference) is not type(candidate):
        return field
    if isinstance(reference, dict):
        for key in sorted(reference.keys() | candidate.keys()):
            subfield = f"{field}.{key}" if field else key
            if key not in reference or key not in candidate:
                return subfield
            if mismatch := receipt_difference(reference[key], candidate[key], subfield):
                return mismatch
    elif isinstance(reference, list):
        if len(reference) != len(candidate):
            return field
        for index, (expected, actual) in enumerate(zip(reference, candidate, strict=True)):
            if mismatch := receipt_difference(expected, actual, f"{field}[{index}]"):
                return mismatch
    elif reference != candidate:
        return field
    return None


def position(flat_index, shape):
    result = []
    for extent in reversed(shape):
        flat_index, component = divmod(flat_index, extent)
        result.append(component)
    return result[::-1]


def load_payload(root, entry, profile):
    def bad(code, field, message, **details):
        return QualificationError(code, field, message, profile=profile, entry=entry, **details)

    path = entry.get("payload")
    if not isinstance(path, str) or not path or "\\" in path or "\x00" in path:
        raise bad("INVALID_RECEIPT", "arrays.payload", "expected a relative POSIX payload path")
    relative = PurePosixPath(path)
    if not relative.parts or relative.is_absolute() or ".." in relative.parts or path != relative.as_posix():
        raise bad("INVALID_RECEIPT", "arrays.payload", "expected a relative POSIX payload path")
    try:
        payload_path = (root / relative).resolve()
        if not payload_path.is_relative_to(root):
            raise bad("INVALID_RECEIPT", "arrays.payload", "payload escapes the fixture directory")
        size = math.prod(entry["shape"]) * 4
        if payload_path.stat().st_size != size:
            raise bad("PAYLOAD_SIZE", "arrays.shape", "payload byte length differs from f32 shape")
        raw = payload_path.read_bytes()
    except (OSError, RuntimeError) as error:
        raise bad("MISSING_PAYLOAD", "arrays.payload", "unable to read referenced payload") from error
    if len(raw) != size:
        raise bad("PAYLOAD_SIZE", "arrays.shape", "payload byte length differs from f32 shape")
    if hashlib.sha256(raw).hexdigest() != entry.get("sha256"):
        raise bad("PAYLOAD_HASH", "arrays.sha256", "payload digest differs from receipt")
    values = array("f")
    values.frombytes(raw)
    if sys.byteorder != "little":
        values.byteswap()
    for index, value in enumerate(values):
        if not math.isfinite(value):
            raise bad("NONFINITE_VALUE", "arrays.payload", "payload contains a nonfinite f32",
                      index=position(index, entry["shape"]))
    return values


def check_array(entry, steps, profile):
    if not isinstance(entry, dict):
        raise QualificationError("INVALID_RECEIPT", "arrays", "expected an array entry", profile=profile)

    def bad(field, message):
        return QualificationError("INVALID_RECEIPT", f"arrays.{field}", message,
                                  profile=profile, entry=entry)

    for field in ("case", "step", "boundary"):
        if not isinstance(entry.get(field), str) or not entry[field]:
            raise bad(field, "expected a nonempty string")
    if (entry["case"], entry["step"]) not in steps:
        raise bad("step", "array has no corresponding step")
    layer = entry.get("layer")
    if "layer" not in entry or (layer is not None and (type(layer) is not int or layer < 0)):
        raise bad("layer", "expected null or a nonnegative layer index")
    dtype = entry.get("reference_dtype")
    if not isinstance(dtype, str) or dtype not in FLOORS:
        raise bad("reference_dtype", "expected float32, float16 or bfloat16")
    for field in ("shape", "source_shape"):
        if not isinstance(entry.get(field), list) or any(
            type(size) is not int or size <= 0 for size in entry[field]
        ):
            raise bad(field, "expected a list of positive axis sizes")
    axes, shape, source_shape, indices = (entry.get(field) for field in
                                         ("axes", "shape", "source_shape", "indices"))
    if not isinstance(axes, list) or any(not isinstance(axis, str) or not axis for axis in axes):
        raise bad("axes", "expected named tensor axes")
    if not isinstance(indices, list) or not len(axes) == len(shape) == len(source_shape) == len(indices):
        raise bad("shape", "wire shape, source shape, axes and indices must share a rank")
    for size, source_size, selection in zip(shape, source_shape, indices, strict=True):
        if selection is None:
            if size != source_size:
                raise bad("shape", "an unsliced wire dimension must match its source dimension")
            continue
        if not isinstance(selection, list) or len(selection) != size or any(
            type(index) is not int or not 0 <= index < source_size for index in selection
        ) or len(set(selection)) != size:
            raise bad("indices", "expected distinct in-range source indices for each wire axis")
    if entry["boundary"] == "logits" and (
        layer is not None or len(shape) != 1 or shape[0] < 2 or indices != [None]
    ):
        raise bad("shape", "logits must be one complete vocabulary row")
    if not isinstance(entry.get("sha256"), str) or re.fullmatch("[a-f0-9]{64}", entry["sha256"]) is None:
        raise bad("sha256", "expected a lowercase SHA-256 digest")


def check_real_steps(steps, profile):
    prior = {}
    for step in steps.values():
        def bad(field, message):
            return QualificationError("INVALID_RECEIPT", f"steps.{field}", message,
                                      profile=profile, entry=step)

        for field in ("prompt_len", "committed_kv", "history_len", "emitted", "oracle_top1"):
            if type(step.get(field)) is not int or step[field] < 0:
                raise bad(field, "expected a nonnegative cursor or token ID")
        for field in ("frontier", "teacher_forced", "emitted_token"):
            if field not in step:
                raise bad(field, "required for a real capture")
        ids = step.get("input_ids")
        if not ids:
            raise bad("input_ids", "forward requires nonempty ordered token IDs")
        earlier = prior.get(step["case"])
        start = earlier["committed_kv"] if earlier else 0
        committed = start + len(ids)
        if step["committed_kv"] != committed:
            raise bad("committed_kv", "expected prior committed KV plus the query length")
        if receipt_difference(step.get("query_positions"), list(range(start, committed)), "query_positions"):
            raise bad("query_positions", "expected contiguous positions starting at the prior KV cursor")
        prompt_len = step["prompt_len"]
        if not prompt_len or (earlier and prompt_len != earlier["prompt_len"]):
            raise bad("prompt_len", "expected one positive prompt length per case")
        if earlier and step["teacher_forced"] != earlier["teacher_forced"]:
            raise bad("teacher_forced", "teacher forcing policy changed during a case")
        if step["phase"] == "prefill":
            if start >= prompt_len or committed > prompt_len:
                raise bad("phase", "prefill can only consume the remaining prompt")
        elif earlier is None or start < prompt_len or ids != [earlier["emitted_token"]]:
            raise bad("input_ids", "decode must consume the token emitted at the previous frontier")
        frontier = committed >= prompt_len
        if step["frontier"] != frontier:
            raise bad("frontier", "only the final prefill chunk and decode steps emit")
        token = step["emitted_token"]
        if frontier:
            if type(token) is not int or token < 0 or (not step["teacher_forced"] and token != step["oracle_top1"]):
                raise bad("emitted_token", "expected one token consistent with the greedy or teacher-forced policy")
        elif token is not None:
            raise bad("emitted_token", "an intermediate prefill chunk does not emit")
        emitted = (earlier["emitted"] if earlier else 0) + frontier
        if step["emitted"] != emitted:
            raise bad("emitted", "expected the number of emitted tokens through this step")
        if step["history_len"] != prompt_len + emitted:
            raise bad("history_len", "expected prompt length plus emitted tokens")
        prior[step["case"]] = step


def check_real_capture(profile, identities, runtime, steps, arrays):
    for field in REAL_IDENTITY_DIGESTS:
        digest = identities.get(field)
        if not isinstance(digest, str) or re.fullmatch("[a-f0-9]{64}", digest) is None:
            raise QualificationError("INVALID_RECEIPT", f"identities.{field}", "expected a SHA-256 digest",
                                     profile=profile)
    if not isinstance(identities.get("components"), dict) or not identities["components"]:
        raise QualificationError("INVALID_RECEIPT", "identities.components", "expected model component identities",
                                 profile=profile)
    if runtime.get("device") != "gpu":
        raise QualificationError("INVALID_RECEIPT", "runtime.device", "expected a GPU capture", profile=profile)
    for field in ("platform", "python"):
        if not isinstance(runtime.get(field), str) or not runtime[field].strip():
            raise QualificationError("INVALID_RECEIPT", f"runtime.{field}", "expected a runtime identity",
                                     profile=profile)
    wheels = runtime.get("wheels")
    if not isinstance(wheels, dict) or any(
        not isinstance(wheels.get(name), str) or not wheels[name].strip() for name in ("mlx", "mlx-lm")
    ) or any(not isinstance(version, str) or not version.strip() for version in wheels.values()):
        raise QualificationError("INVALID_RECEIPT", "runtime.wheels", "expected observed MLX and MLX-LM wheels",
                                 profile=profile)
    check_real_steps(steps, profile)

    layers, hidden, q_heads, kv_heads = REAL_PROFILES[profile]
    head_dim, vocab_size = 128, 151936
    expected = set()
    for step_key, step in steps.items():
        committed = step["committed_kv"]
        query = len(step["input_ids"])
        hidden_axes = ["B", "Q", "D"]
        hidden_shape = [1, query, hidden]
        boundaries = [
            (None, "embedding", hidden_axes, hidden_shape),
            (None, "final_norm", hidden_axes, hidden_shape),
            (None, "logits", ["Vocab"], [vocab_size]),
        ]
        for layer in layers:
            for boundary in REAL_LAYER_HIDDEN:
                shape = [1, query, q_heads * head_dim] if boundary == "attn_before_o_proj" else hidden_shape
                boundaries.append((layer, boundary, hidden_axes, shape))
            for edge in ("before", "after"):
                boundaries.extend([
                    (layer, f"q_{edge}_rope", ["B", "Hq", "Q", "D"], [1, q_heads, query, head_dim]),
                    (layer, f"k_{edge}_rope", ["B", "Hkv", "Q", "D"], [1, kv_heads, query, head_dim]),
                ])
            for boundary in ("k_cache", "v_cache"):
                boundaries.append((layer, boundary, ["B", "Hkv", "K", "D"], [1, kv_heads, committed, head_dim]))

        selections = {
            "B": [0], "Q": sorted({0, query - 1}), "Hq": [0, q_heads - 1],
            "Hkv": [0, kv_heads - 1], "Vocab": None,
            "K": sorted({0, min(step["prompt_len"], committed) - 1, committed - 1}),
        }
        for layer, boundary, axes, shape in boundaries:
            key = step_key + (layer, boundary)
            expected.add(key)
            if key not in arrays:
                entry = {**step, "layer": layer, "boundary": boundary}
                raise QualificationError("MISSING_BOUNDARY", f"arrays.{boundary}", "required boundary is absent",
                                         profile=profile, entry=entry)
            entry = arrays[key]
            indices = [
                sorted({0, 1, size // 2, size - 1}) if axis == "D" else selections[axis]
                for axis, size in zip(axes, shape, strict=True)
            ]
            for field, value in (("axes", axes), ("source_shape", shape), ("indices", indices)):
                if entry[field] != value:
                    raise QualificationError("INVALID_BOUNDARY", f"arrays.{field}",
                                             "metadata differs from the declared capture coordinates",
                                             profile=profile, entry=entry)
    for key, entry in arrays.items():
        if key not in expected:
            raise QualificationError("UNEXPECTED_BOUNDARY", "arrays", "boundary or layer is outside the capture",
                                     profile=profile, entry=entry)


@dataclass
class Fixture:
    profile: str
    digest: str
    metadata: dict
    steps: dict
    arrays: dict
    payloads: dict


def coordinate(entry):
    return tuple(entry[key] for key in COORDINATE_FIELDS)


def read_fixture(path):
    root = path.resolve()
    receipt, digest = read_json(root / "fixture.json", "fixture.json")
    if not isinstance(receipt, dict) or type(receipt.get("schema_version")) is not int or receipt["schema_version"] != 1:
        raise QualificationError("INVALID_RECEIPT", "schema_version", "expected fixture schema version 1")
    profile = receipt.get("profile")
    if not isinstance(profile, str) or not profile:
        raise QualificationError("INVALID_RECEIPT", "profile", "expected a nonempty profile")
    for field, kind in (("identities", dict), ("runtime", dict), ("text_cases", list),
                        ("steps", list), ("arrays", list)):
        if not isinstance(receipt.get(field), kind) or not receipt[field]:
            raise QualificationError("INVALID_RECEIPT", field, f"expected a nonempty {kind.__name__}",
                                     profile=profile)

    steps = {}
    for step in receipt["steps"]:
        if not isinstance(step, dict) or any(not isinstance(step.get(key), str) or not step[key]
                                             for key in ("case", "step")) or step.get("phase") not in FRONTIER_PHASES:
            raise QualificationError("INVALID_RECEIPT", "steps", "expected named steps with a known phase",
                                     profile=profile)
        key = (step["case"], step["step"])
        if key in steps:
            raise QualificationError("INVALID_RECEIPT", "steps", "duplicate step", profile=profile, entry=step)
        for field in ("frontier", "teacher_forced"):
            if field in step and type(step[field]) is not bool:
                raise QualificationError("INVALID_RECEIPT", f"steps.{field}", "expected a boolean",
                                         profile=profile, entry=step)
        ids = step.get("input_ids", [])
        if not isinstance(ids, list) or any(type(token) is not int or token < 0 for token in ids):
            raise QualificationError("INVALID_RECEIPT", "steps.input_ids", "expected ordered token IDs",
                                     profile=profile, entry=step)
        steps[key] = step

    arrays = {}
    seen_payloads = set()
    for entry in receipt["arrays"]:
        check_array(entry, steps, profile)
        key = coordinate(entry)
        if key in arrays:
            raise QualificationError("INVALID_RECEIPT", "arrays", "duplicate array coordinate",
                                     profile=profile, entry=entry)
        arrays[key] = entry
        payload = entry.get("payload")
        if isinstance(payload, str):
            if payload in seen_payloads:
                raise QualificationError("INVALID_RECEIPT", "arrays.payload", "duplicate payload path",
                                         profile=profile, entry=entry)
            seen_payloads.add(payload)
    if profile in REAL_PROFILES:
        check_real_capture(profile, receipt["identities"], receipt["runtime"], steps, arrays)
    payloads = {key: load_payload(root, entry, profile) for key, entry in arrays.items()}
    for key, step in steps.items():
        logits = key + (None, "logits")
        if logits not in arrays:
            raise QualificationError("INVALID_RECEIPT", "arrays.logits", "step lacks full logits",
                                     profile=profile, entry=step)
        if "oracle_top1" in step:
            values = payloads[logits]
            expected_top1 = max(range(len(values)), key=values.__getitem__)
            if type(step["oracle_top1"]) is not int or step["oracle_top1"] != expected_top1:
                raise QualificationError("INVALID_RECEIPT", "steps.oracle_top1",
                                         "recorded top token differs from payload",
                                         profile=profile, entry=arrays[logits])
    metadata = {key: value for key, value in receipt.items() if key not in ("arrays", "steps")}
    return Fixture(profile, digest, metadata, steps, arrays, payloads)


@dataclass
class Dispersion:
    count: int = 0
    max_absolute_error: float = 0.0
    max_relative_error: float = 0.0
    squared_error: float = 0.0
    low_range_max_absolute_error: float = 0.0
    high_range_max_relative_error: float = 0.0
    logits_rows: int = 0
    top1_matches: int = 0
    top2_matches: int = 0

    def record(self, expected, observed):
        magnitude = abs(expected)
        absolute = abs(observed - expected)
        relative = absolute / max(magnitude, RELATIVE_DENOMINATOR_FLOOR)
        self.count += 1
        self.max_absolute_error = max(self.max_absolute_error, absolute)
        self.max_relative_error = max(self.max_relative_error, relative)
        self.squared_error += absolute * absolute
        if magnitude <= 1:
            self.low_range_max_absolute_error = max(self.low_range_max_absolute_error, absolute)
        else:
            self.high_range_max_relative_error = max(self.high_range_max_relative_error, relative)
        return absolute

    def summary(self):
        return {
            "count": self.count,
            "max_absolute_error": self.max_absolute_error,
            "max_relative_error": self.max_relative_error,
            "rms_error": math.sqrt(self.squared_error / self.count) if self.count else 0.0,
            "low_range_max_absolute_error": self.low_range_max_absolute_error,
            "high_range_max_relative_error": self.high_range_max_relative_error,
            "logits_rows": self.logits_rows, "top1_matches": self.top1_matches,
            "top2_matches": self.top2_matches,
        }


def check_tolerances(tolerances, reference):
    details = {"artifact": "tolerances.json", "profile": reference.profile}
    if not isinstance(tolerances, dict) or type(tolerances.get("schema_version")) is not int or tolerances["schema_version"] != 1:
        raise QualificationError("INVALID_TOLERANCE", "schema_version", "expected tolerance schema version 1",
                                 **details)
    if tolerances.get("profile") != reference.profile:
        raise QualificationError("IDENTITY_MISMATCH", "profile", "tolerance profile differs from reference",
                                 **details)
    if tolerances.get("status") != "PASS":
        raise QualificationError("INVALID_TOLERANCE", "status", "tolerance table did not pass qualification",
                                 **details)
    if tolerances.get("anchor_fixture_sha256") != reference.digest:
        raise QualificationError("IDENTITY_MISMATCH", "anchor_fixture_sha256",
                                 "tolerance anchor differs from reference receipt", **details)
    table = tolerances.get("boundaries")
    if not isinstance(table, dict) or any(not isinstance(rows, dict) for rows in table.values()):
        raise QualificationError("INVALID_TOLERANCE", "boundaries", "expected rows grouped by dtype",
                                 **details)
    checked = {}
    for entry in reference.arrays.values():
        dtype, boundary = entry["reference_dtype"], entry["boundary"]
        if (dtype, boundary) in checked:
            continue
        row = table.get(dtype, {}).get(boundary)
        field = f"boundaries.{dtype}.{boundary}"
        if row is None:
            raise QualificationError("MISSING_TOLERANCE", field, "required boundary/dtype row is absent",
                                     entry=entry, **details)
        limit = tuple(row.get(name) for name in ("atol", "rtol")) if isinstance(row, dict) else (None, None)
        max_f32 = float.fromhex("0x1.fffffep127")
        if any(type(value) not in (int, float) or not 0 <= value <= sys.float_info.max for value in limit) or (
            not math.isfinite(limit[0] + limit[1] * max_f32)
        ):
            raise QualificationError("INVALID_TOLERANCE", field, "atol and rtol must be finite and nonnegative",
                                     entry=entry, **details)
        checked[dtype, boundary] = limit
    return checked


def step_difference(reference, candidate):
    """Identify changed policy/inputs and the last comparable prefix in each affected case."""
    reference_cases = {}
    candidate_cases = {}
    for fixture, cases in ((reference, reference_cases), (candidate, candidate_cases)):
        for step in fixture.steps.values():
            cases.setdefault(step["case"], []).append(step)
    failures = {}
    blocked = set()
    for case in dict.fromkeys([*reference_cases, *candidate_cases]):
        expected_steps = reference_cases.get(case, ())
        observed_steps = candidate_cases.get(case, ())
        for expected, observed in zip_longest(expected_steps, observed_steps):
            if case not in failures:
                # oracle_top1 was independently checked against the full logits. Policy
                # outputs and model inputs (including forced token IDs) are exact.
                before = {k: v for k, v in expected.items() if k != "oracle_top1"} if expected else None
                after = {k: v for k, v in observed.items() if k != "oracle_top1"} if observed else None
                if expected and observed and ("oracle_top1" in expected) != ("oracle_top1" in observed):
                    before, after = expected, observed
                field = receipt_difference(before, after, "steps")
                if not field:
                    continue
                step = expected or observed
                if before is not None and after is not None and field == "steps.emitted_token" and (
                    not receipt_difference({**before, "emitted_token": None},
                                           {**after, "emitted_token": None}, "steps")
                ):
                    failures[case] = (step, field)
                    continue
                failures[case] = (step, field)
            if expected is not None:
                blocked.add((case, expected["step"]))
            if observed is not None:
                blocked.add((case, observed["step"]))
    return failures, blocked, reference_cases, candidate_cases


def logits_rank(values):
    return heapq.nlargest(2, range(len(values)), key=lambda index: (values[index], -index))


def classify(row, limit):
    atol, rtol = limit
    row["error_bound"] = atol + rtol * row["max_absolute_reference_logit"]
    row["classification"] = (
        "stable" if row["margin"] > 2 * row["error_bound"] and row["top1_agreement"] else "diagnostic"
    )


def record_logits(entry, step, expected, observed, summary, limit, *, identical):
    reference_top2 = logits_rank(expected)
    candidate_top2 = reference_top2 if identical else logits_rank(observed)
    top1_agreement = reference_top2[0] == candidate_top2[0]
    top2_agreement = reference_top2 == candidate_top2
    summary.logits_rows += 1
    summary.top1_matches += top1_agreement
    summary.top2_matches += top2_agreement
    top1, top2 = reference_top2
    row = {
        **{key: entry[key] for key in (*COORDINATE_FIELDS, "reference_dtype")},
        "phase": step["phase"], "frontier": step.get("frontier", False),
        "teacher_forced": step.get("teacher_forced", False),
        "reference_top2": reference_top2, "candidate_top2": candidate_top2,
        "reference_top2_values": [expected[index] for index in reference_top2],
        "candidate_top2_values": [observed[index] for index in candidate_top2],
        "top1_agreement": top1_agreement, "top2_agreement": top2_agreement,
        "margin": expected[top1] - expected[top2],
        "max_absolute_reference_logit": max(map(abs, expected)),
    }
    if limit is not None:
        classify(row, limit)
    return row


def report_for(profile=None):
    return {
        "schema_version": 1, "status": "PASS", "profile": profile,
        "first_divergence": None, "boundaries": {}, "logits": [], "stopped_trajectories": [],
    }


def add_failure(report, error):
    if report["first_divergence"] is None:
        report["status"] = "FAIL"
        report["first_divergence"] = error.diagnostic


def compare_loaded(reference, candidate, limits=None, calibration=None):
    report = report_for(reference.profile)
    report["reference_fixture_sha256"] = reference.digest
    report["candidate_fixture_sha256"] = candidate.digest
    if field := receipt_difference(reference.metadata, candidate.metadata, ""):
        error = QualificationError("IDENTITY_MISMATCH", field, "reference and candidate metadata differ",
                                   profile=reference.profile)
        add_failure(report, error)
        return report

    failures, blocked, reference_cases, candidate_cases = step_difference(reference, candidate)
    shared_steps = reference.steps.keys() & candidate.steps.keys()
    if tuple(key for key in reference.steps if key in shared_steps) != tuple(
        key for key in candidate.steps if key in shared_steps
    ):
        error = QualificationError("STEP_MISMATCH", "steps.order", "reference and candidate step order differs",
                                   profile=reference.profile)
        add_failure(report, error)
    for step, field in failures.values():
        error = QualificationError("STEP_MISMATCH", field, "reference and candidate steps differ",
                                   profile=reference.profile, entry=step)
        add_failure(report, error)
    divergent_cases = set(failures)

    # Check complete tensor metadata before making any elementwise comparisons.
    pairs = {}
    for key in dict.fromkeys([*reference.arrays, *candidate.arrays]):
        if key[:2] in blocked:
            continue
        expected = reference.arrays.get(key)
        observed = candidate.arrays.get(key)
        if expected is None or observed is None:
            field = "arrays"
        else:
            field = receipt_difference(
                {k: v for k, v in expected.items() if k != "sha256"},
                {k: v for k, v in observed.items() if k != "sha256"},
                "arrays",
            )
        if field:
            entry = expected or observed
            error = QualificationError("ARRAY_MISMATCH", field, "reference and candidate array metadata differ",
                                       profile=reference.profile, entry=entry)
            add_failure(report, error)
            divergent_cases.add(entry["case"])
        else:
            pairs[key] = expected

    stats = {}
    for key, entry in pairs.items():
        dtype_boundary = entry["reference_dtype"], entry["boundary"]
        limit = limits[dtype_boundary] if limits is not None else None
        summary = stats.setdefault(dtype_boundary, Dispersion())
        expected, observed = reference.payloads[key], candidate.payloads[key]
        aggregate = (
            calibration.setdefault(dtype_boundary, Dispersion()) if calibration is not None else None
        )
        identical = entry["sha256"] == candidate.arrays[key]["sha256"]
        if identical:
            summary.count += len(expected)
            if aggregate is not None:
                aggregate.count += len(expected)
        differences = () if identical else zip(expected, observed, strict=True)
        for flat_index, (value, candidate_value) in enumerate(differences):
            absolute = summary.record(value, candidate_value)
            if aggregate is not None:
                aggregate.record(value, candidate_value)
            if limit is not None and absolute > limit[0] + limit[1] * abs(value):
                if report["first_divergence"] is None:
                    index = position(flat_index, entry["shape"])
                    source_index = [axis[i] if axis is not None else i
                                    for axis, i in zip(entry["indices"], index, strict=True)]
                    error = QualificationError(
                        "VALUE_MISMATCH", "arrays.payload", "absolute error exceeds atol + rtol * abs(reference)",
                        profile=reference.profile, entry=entry, index=index, source_index=source_index,
                        reference_value=value, candidate_value=candidate_value, absolute_error=absolute,
                        allowed_error=limit[0] + limit[1] * abs(value),
                    )
                    add_failure(report, error)
                divergent_cases.add(entry["case"])
        if entry["boundary"] == "logits":
            row = record_logits(entry, reference.steps[key[:2]], expected, observed, summary, limit,
                                identical=identical)
            report["logits"].append(row)
            if aggregate is not None:
                aggregate.logits_rows += 1
                aggregate.top1_matches += row["top1_agreement"]
                aggregate.top2_matches += row["top2_agreement"]

    for (dtype, boundary), summary in stats.items():
        report["boundaries"].setdefault(dtype, {})[boundary] = summary.summary()

    def prompt_ids(steps):
        return [token for step in steps if step["phase"] == "prefill"
                for token in step.get("input_ids", [])]

    for case, (step, field) in failures.items():
        if step.get("teacher_forced"):
            continue
        prompt = prompt_ids(reference_cases.get(case, ()))
        twins = [
            {"case": twin, "status": "FAIL" if twin in divergent_cases else "PASS"}
            for twin, steps in reference_cases.items()
            if twin in candidate_cases and steps[0].get("teacher_forced") and prompt
            and prompt_ids(steps) == prompt and any(key[0] == twin for key in pairs)
        ]
        report["stopped_trajectories"].append({
            "case": case, "step": step["step"], "field": field, "reason": "greedy_step_mismatch",
            "teacher_forced_twins": twins,
        })
    return report


def compare(reference: Path, candidate: Path, tolerances: dict) -> dict:
    """Check a candidate's exact metadata and numeric payloads against a reference."""
    profile = None
    try:
        anchor = read_fixture(reference)
        profile = anchor.profile
        observed = read_fixture(candidate)
        limits = check_tolerances(tolerances, anchor)
        return compare_loaded(anchor, observed, limits)
    except QualificationError as error:
        report = report_for(profile or error.diagnostic["profile"])
        add_failure(report, error)
        return report


def require_pass(report, run):
    if report["status"] != "PASS":
        diagnostic = report["first_divergence"]
        coordinates = "/".join(str(diagnostic[key]) for key in COORDINATE_FIELDS
                               if diagnostic[key] is not None)
        message = diagnostic["message"]
        if coordinates:
            message = f"{coordinates}: {message}"
        artifact = diagnostic["artifact"]
        if artifact == "fixture.json":
            artifact = f"{run}/{artifact}"
        raise QualificationError(diagnostic["code"], diagnostic["field"], message,
                                 profile=report["profile"], entry=diagnostic,
                                 index=diagnostic["index"], artifact=artifact)


def frozen_frontiers(anchor, reports, limits):
    logits = []
    first_decode = set()
    seen_decode = set()
    for step in anchor.steps.values():
        case = step["case"]
        if step["phase"] == "decode" and case not in seen_decode:
            first_decode.add((case, step["step"]))
            seen_decode.add(case)
    stable_frontiers = dict.fromkeys(FRONTIER_PHASES, None)
    for repeated_rows in zip(*(report["logits"] for report in reports), strict=True):
        row = dict(repeated_rows[0])
        row.pop("candidate_top2")
        row.pop("candidate_top2_values")
        row["top1_agreement"] = all(run_row["top1_agreement"] for run_row in repeated_rows)
        row["top2_agreement"] = all(run_row["top2_agreement"] for run_row in repeated_rows)
        classify(row, limits[row["reference_dtype"], row["boundary"]])
        logits.append(row)
        phase = row["phase"]
        early_frontier = phase == "prefill" or (row["case"], row["step"]) in first_decode
        if row["classification"] == "stable" and row["frontier"] and not row["teacher_forced"] and early_frontier:
            if stable_frontiers[phase] is None:
                stable_frontiers[phase] = {"case": row["case"], "step": row["step"], "margin": row["margin"]}
    return logits, stable_frontiers


def read_run(root, run):
    try:
        return read_fixture(root / run)
    except QualificationError as error:
        diagnostic = error.diagnostic
        raise QualificationError(
            diagnostic["code"], diagnostic["field"], diagnostic["message"], profile=diagnostic["profile"],
            entry=diagnostic, index=diagnostic["index"], artifact=f"{run}/{diagnostic['artifact']}",
        ) from error


def freeze(calibration: Path, holdout: Path) -> dict:
    """Freeze bounds using r01–r03 and validate r04–r06 against the fixed anchor."""
    runs = [(calibration if index < 4 else holdout, f"r{index:02}") for index in range(1, 7)]
    if len({(root / run).resolve() for root, run in runs}) != 6:
        raise QualificationError("REUSED_RUN", "runs", "calibration and holdout require six distinct directories")
    anchor = read_run(*runs[0])
    aggregate = {}
    calibration_reports = []
    for root, run in runs[1:3]:
        report = compare_loaded(anchor, read_run(root, run), calibration=aggregate)
        require_pass(report, run)
        calibration_reports.append({"run": run, **report})

    boundaries = {}
    for (dtype, boundary), summary in aggregate.items():
        base_atol, base_rtol = FLOORS[dtype]
        atol = max(base_atol, DISPERSION_MULTIPLIER * summary.low_range_max_absolute_error)
        rtol = max(base_rtol, DISPERSION_MULTIPLIER * summary.high_range_max_relative_error)
        boundaries.setdefault(dtype, {})[boundary] = {
            "atol": atol, "rtol": rtol, "base_atol": base_atol, "base_rtol": base_rtol,
            "expanded_from_floor": atol > base_atol or rtol > base_rtol,
            "calibration": summary.summary(),
        }
    table = {
        "schema_version": 1, "status": "PASS", "profile": anchor.profile,
        "anchor_fixture_sha256": anchor.digest, "anchor_run": "r01", "boundaries": boundaries,
        "calculation": {
            "multiplier": DISPERSION_MULTIPLIER,
            "relative_denominator_floor": RELATIVE_DENOMINATOR_FLOOR,
            "atol": "max(base_atol, multiplier * max_absolute_error for abs(reference) <= 1)",
            "rtol": "max(base_rtol, multiplier * max_relative_error for abs(reference) > 1)",
            "verify": "abs(candidate - reference) <= atol + rtol * abs(reference)",
        },
        "calibration": calibration_reports, "holdout": [],
    }
    limits = check_tolerances(table, anchor)
    for report in calibration_reports:
        for row in report["logits"]:
            classify(row, limits[row["reference_dtype"], row["boundary"]])
    for root, run in runs[3:]:
        report = compare_loaded(anchor, read_run(root, run), limits)
        require_pass(report, run)
        table["holdout"].append({"run": run, **report})

    table["logits"], table["stable_frontiers"] = frozen_frontiers(
        anchor, [*calibration_reports, *table["holdout"]], limits,
    )
    if anchor.profile == "tiny-gqa" or anchor.profile.startswith("qwen2.5-"):
        for phase, frontier in table["stable_frontiers"].items():
            if frontier is None:
                raise QualificationError("MISSING_STABLE_FRONTIER", f"stable_frontiers.{phase}",
                                         "no stable greedy frontier across all runs", profile=anchor.profile)
    return table


def write_report(path, result, *, input_dirs, input_files=()):
    destination = path.resolve()
    if any(destination.is_relative_to(root.resolve()) for root in input_dirs) or any(
        destination == source.resolve() for source in input_files
    ):
        raise QualificationError("OUTPUT_OVERLAP", "out", "output intersects a qualification input",
                                 artifact=path.name)
    temporary = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
        temporary.replace(path)
    except OSError as error:
        raise QualificationError("OUTPUT_WRITE", "out", "unable to write report", artifact=path.name) from error
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze_parser = commands.add_parser("freeze")
    for name in ("calibration", "holdout", "out"):
        freeze_parser.add_argument(f"--{name}", type=Path, required=True)
    verify_parser = commands.add_parser("verify")
    for name in ("reference", "candidate", "tolerances", "out"):
        verify_parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "freeze":
            table = freeze(args.calibration, args.holdout)
            write_report(args.out, table, input_dirs=(args.calibration, args.holdout))
            print(f"{table['profile']}: PASS (3 calibration, 3 holdout runs)")
        else:
            try:
                tolerances, _ = read_json(args.tolerances, "tolerances.json")
                report = compare(args.reference, args.candidate, tolerances)
            except QualificationError as error:
                report = report_for()
                add_failure(report, error)
            write_report(args.out, report, input_dirs=(args.reference, args.candidate),
                         input_files=(args.tolerances,))
            require_pass(report, "candidate")
            print(f"{report['profile']}: PASS ({len(report['logits'])} full logits rows)")
    except QualificationError as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
