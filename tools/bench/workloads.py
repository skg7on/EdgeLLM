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

"""Expand the checked-in benchmark recipes into immutable request manifests."""

import hashlib
from pathlib import Path
from typing import Sequence

from tools.bench.contract import digest, read_json, validate_requests, _digest, _uint
from tools.convert.lock_model import verify_checkpoint

ROOT = Path(__file__).resolve().parents[2]
POLICY = "ignore_eos_fixed_count"


def load_profile(path: Path) -> dict:
    profile = read_json(path)
    if profile.get("schema") != 1 or profile.get("profile") not in {
        "interactive", "mixed", "prefix", "pressure",
    }:
        raise ValueError(f"{path}: unsupported profile")
    cohorts = profile.get("cohorts")
    if not isinstance(cohorts, list) or not cohorts:
        raise ValueError(f"{path}: missing cohorts")
    if len({row["id"] for row in cohorts}) != len(cohorts):
        raise ValueError(f"{path}: duplicate cohort ID")
    return profile


def model_identity(model_lock: dict) -> dict:
    revision = model_lock["revision"]
    digests = model_lock["digests"]
    for field in ("manifest_sha256", "config_sha256", "weight_sha256",
                  "tokenizer_sha256", "quantization_sha256"):
        value = digests.get(field)
        if (not isinstance(value, str) or not value.startswith("sha256:")
                or len(value) != 71):
            raise ValueError(f"model lock: missing or invalid {field}")
    if (model_lock["verification"]["real_model_files"] != "PASS"
            or not revision["resolved_commit"] or revision["status"] != "PASS"):
        raise ValueError("model lock: no verified snapshot revision")
    return {
        "id": model_lock["id"], "repository": revision["repository"],
        "revision": revision["resolved_commit"], "layers": model_lock["config"]["num_hidden_layers"],
        **{key: value for key, value in digests.items() if value is not None},
    }


def verify_snapshot(model_root: Path, model_lock: dict) -> dict:
    identity = model_identity(model_lock)
    if not model_root.is_dir():
        raise FileNotFoundError(f"missing snapshot directory: {model_root}")
    verify_checkpoint(model_lock, model_root)
    return identity


def special_ids(model_lock: dict) -> set[int]:
    tokenizer = model_lock["tokenizer"]
    markers = {entry["id"] for entry in tokenizer["special_tokens"].values() if entry}
    markers.update(tokenizer["ordered_stop_ids"])
    markers.update(entry["id"] for entry in tokenizer["added_tokens"] if entry["special"])
    return markers


def token_pool(tokenizer, corpus: str, model_lock: dict) -> list[int]:
    excluded = special_ids(model_lock)
    return [token for token in tokenizer.encode(corpus, add_special_tokens=False)
            if token not in excluded]


def _component(pool: Sequence[int], namespace: str, name: str, length: int) -> list[int]:
    return [
        pool[int.from_bytes(hashlib.sha256(f"{namespace}:{name}:{position}".encode()).digest()[:8],
                            "big") % len(pool)]
        for position in range(length)
    ]


def build_workload(profile: dict, cohort_id: str, model_lock: dict,
                   token_pool: Sequence[int]) -> tuple[dict, dict]:
    cohort = next((row for row in profile["cohorts"] if row["id"] == cohort_id), None)
    if cohort is None:
        raise ValueError(f"unknown cohort: {cohort_id}")
    model = model_identity(model_lock)
    config = model_lock["config"]
    vocab = config["vocab_size"]
    if (len(token_pool) < 256 or len(set(token_pool)) < 2
            or any(type(token) is not int or not 0 <= token < vocab for token in token_pool)
            or special_ids(model_lock).intersection(token_pool)):
        raise ValueError("invalid token pool: expected >=256 non-special IDs within vocabulary")
    context, batch = cohort["context"], cohort["batch"]
    if not 0 < context <= config["max_position_embeddings"] or batch not in (1, 2, 4):
        raise ValueError(f"{cohort_id}: invalid context or batch")
    if cohort["waves"] < 1 or cohort["interval_ms"] < 0:
        raise ValueError(f"{cohort_id}: invalid schedule")

    family = profile["profile"]
    namespace = f"{profile['seed']}:{family}"
    if family == "interactive":
        namespace += f":{cohort_id}"
    prefix_length = cohort.get("prefix_tokens", 0)
    prefix = _component(token_pool, namespace, "common-prefix", prefix_length)
    cache_state = ({"kind": "seeded_prefix", "offset": prefix_length, "seed_sha256": digest(prefix)}
                   if cohort.get("seeded") else {"kind": "empty", "offset": 0})
    fixture = {}
    requests = []
    suffixes = set()
    for wave in range(cohort["waves"]):
        for shape in cohort["requests"]:
            prompt, output = shape["prompt"], shape["output"]
            if (not prefix_length < prompt or output < 2 or prompt + output > context
                    or prefix_length and prefix_length * 4 < prompt * 3):
                raise ValueError(f"{cohort_id}: invalid prefix, output, or context envelope")
            request_id = f"r{len(requests):04d}"
            suffix = _component(token_pool, namespace, request_id, prompt - prefix_length)
            if prefix_length and tuple(suffix) in suffixes:
                raise ValueError(f"{request_id}: duplicate private suffix")
            if prefix_length:
                suffixes.add(tuple(suffix))
            ids = prefix + suffix
            fixture[request_id] = ids
            requests.append({
                "id": request_id, "scheduled_ns": (wave * cohort["interval_ms"] + shape["at_ms"]) * 1_000_000,
                "prompt_sha256": digest(ids), "max_tokens": output, "cache": cache_state,
            })
    validate_requests(requests)
    lock = {
        "schema": 1, "kind": "workload", "profile": family, "cohort": cohort_id,
        "model": model, "context": context, "batch": batch, "requests": requests,
        "prompt_lengths": {request_id: len(ids) for request_id, ids in fixture.items()},
        "input_sha256": digest(fixture), "trace_sha256": digest(requests),
        "token_pool_sha256": digest(list(token_pool)), "adapter": "single" if batch == 1 else "batch",
        "kv_dtype": "float16", "eos_policy": POLICY, "cache": cache_state,
        "sampler": {"kind": "argmax", "temperature": 0, "seed": profile["seed"]},
        "prefill_step_size": 2048, "prefill_batch_size": 1, "repetitions": 10 if batch == 1 else 5,
        "warmups": 1, "warmup_requests": len(cohort["requests"]),
        "cap_bytes": cohort.get("cap_bytes"), "cap_policy": "full_dense_kv" if cohort.get("cap_bytes") else "uncapped",
        "conditional": cohort.get("conditional", False),
        "kv_bytes_per_token": 4 * config["num_hidden_layers"] * config["num_key_value_heads"] * config["head_dim"],
    }
    lock["workload_sha256"] = digest(lock)
    return lock, fixture


def validate_workload(workload: dict) -> None:
    if (workload.get("schema") != 1 or workload.get("kind") != "workload"
            or workload.get("eos_policy") != POLICY
            or workload.get("adapter") not in ("single", "batch")):
        raise ValueError("unsupported workload")
    required = {"profile", "cohort", "model", "context", "batch", "requests", "prompt_lengths",
                "input_sha256", "trace_sha256", "token_pool_sha256", "workload_sha256",
                "kv_dtype", "cache", "sampler", "prefill_step_size", "prefill_batch_size",
                "repetitions", "warmups", "warmup_requests", "cap_bytes", "cap_policy",
                "conditional", "kv_bytes_per_token"}
    if missing := required - workload.keys():
        raise ValueError(f"workload: missing {', '.join(sorted(missing))}")
    model = workload["model"]
    if (not isinstance(model, dict)
            or any(not _digest(model.get(key)) for key in ("manifest_sha256", "config_sha256",
                    "weight_sha256", "tokenizer_sha256", "quantization_sha256"))
            or not isinstance(model.get("revision"), str) or len(model["revision"]) != 40
            or not _uint(model.get("layers")) or not model["layers"]):
        raise ValueError("workload: incomplete model identity")
    batch, cap = workload["batch"], workload["cap_bytes"]
    if (type(batch) is not int or batch not in (1, 2, 4)
            or (batch == 1) != (workload["adapter"] == "single")
            or (cap is not None and (not _uint(cap) or not cap))
            or workload["cap_policy"] != ("full_dense_kv" if cap else "uncapped")
            or workload["kv_dtype"] != "float16"):
        raise ValueError("workload: invalid batch, cap policy, or KV dtype")
    if not all(_uint(workload[key]) and workload[key] for key in (
            "context", "kv_bytes_per_token", "repetitions", "warmups", "warmup_requests",
            "prefill_step_size", "prefill_batch_size")):
        raise ValueError("workload: missing or invalid positive integer settings")
    if (workload["warmups"] != 1 or workload["warmup_requests"] > len(workload["requests"])
            or not _digest(workload["input_sha256"]) or not _digest(workload["token_pool_sha256"])):
        raise ValueError("workload: invalid warmup or fixture identity")
    sampler = workload["sampler"]
    if (not isinstance(sampler, dict) or set(sampler) != {"kind", "temperature", "seed"}
            or sampler["kind"] != "argmax" or not _uint(sampler["temperature"])
            or sampler["temperature"] != 0 or not _uint(sampler["seed"])):
        raise ValueError("workload: invalid sampler identity")
    if digest({key: value for key, value in workload.items() if key != "workload_sha256"}) != workload.get("workload_sha256"):
        raise ValueError("workload_sha256: workload identity mismatch")
    validate_requests(workload["requests"])
    if digest(workload["requests"]) != workload["trace_sha256"]:
        raise ValueError("trace_sha256: arrival identity mismatch")
    if workload["prompt_lengths"].keys() != {row["id"] for row in workload["requests"]}:
        raise ValueError("prompt_lengths: request identity mismatch")
    for row in workload["requests"]:
        length = workload["prompt_lengths"][row["id"]]
        if (not _uint(length) or length <= row["cache"]["offset"]
                or length + row["max_tokens"] > workload["context"]
                or row["cache"] != workload["cache"]):
            raise ValueError(f"{row['id']}: invalid prompt length or cache under workload lock")


def phase_workload(workload, warmup=False):
    limit = workload["warmup_requests"] if warmup else 1
    requests = workload["requests"][:limit]
    if not warmup:
        requests = [{**row, "cache": {"kind": "empty", "offset": 0}} for row in requests]
    lengths = {row["id"]: workload["prompt_lengths"][row["id"]] for row in requests}
    return {**workload, "requests": requests, "prompt_lengths": lengths}


def validate_fixture(workload: dict, fixture: dict) -> None:
    validate_workload(workload)
    expected = validate_requests(workload["requests"])
    if fixture.keys() != expected.keys():
        raise ValueError("fixture request IDs differ from workload")
    for request_id, tokens in fixture.items():
        row = expected[request_id]
        if (len(tokens) != workload["prompt_lengths"][request_id]
                or len(tokens) + row["max_tokens"] > workload["context"]
                or digest(tokens) != row["prompt_sha256"]):
            raise ValueError(f"{request_id}: prompt_sha256 or context mismatch")
        offset = row["cache"]["offset"]
        if offset and digest(tokens[:offset]) != row["cache"]["seed_sha256"]:
            raise ValueError(f"{request_id}: cache seed_sha256 mismatch")
    if digest(fixture) != workload["input_sha256"]:
        raise ValueError("input_sha256: fixture identity mismatch")
