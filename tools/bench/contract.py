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

"""Portable schema, lifecycle validation, and replay metrics."""

from collections import Counter, defaultdict, deque
import gzip
import hashlib
import json
from pathlib import Path
import re
from typing import Sequence


def canonical_json(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value) -> str:
    return "sha256:" + hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest()


def _unique_object(entries):
    result = {}
    for key, value in entries:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _nonfinite(value):
    raise ValueError(f"nonfinite JSON number: {value}")


def parse_json(text: str):
    result = json.loads(text, object_pairs_hook=_unique_object, parse_constant=_nonfinite)
    canonical_json(result)  # Also rejects overflow from finite-looking exponents.
    return result


def read_json(path: Path):
    try:
        return parse_json(path.read_text(encoding="utf-8"))
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error


def write_json(path: Path, value) -> None:
    path.write_text(canonical_json(value) + "\n", encoding="utf-8")


def load_jsonl(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        records = []
        for number, line in enumerate(stream, 1):
            try:
                records.append(parse_json(line))
            except ValueError as error:
                raise ValueError(f"{path}:{number}: {error}") from error
        return records


def assert_matched(left: dict, right: dict) -> None:
    """Compare the declared identity projection before reporting digest mismatches."""
    def compare(a, b, path):
        if isinstance(a, dict) and isinstance(b, dict):
            ordered = sorted(a.keys() | b.keys(), key=lambda key: (key.endswith("_sha256"), key))
            for key in ordered:
                child = f"{path}.{key}" if path else key
                if key not in a or key not in b:
                    raise ValueError(f"{child}: missing identity field")
                compare(a[key], b[key], child)
        elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
            for index, (left, right) in enumerate(zip(a, b)):
                compare(left, right, f"{path}[{index}]")
        elif type(a) is not type(b) or a != b:
            raise ValueError(f"{path}: unmatched identity")

    compare(left, right, "")


def nearest_rank(values: Sequence[int], percentile: int) -> int | None:
    if type(percentile) is not int or not 1 <= percentile <= 100:
        raise ValueError("percentile must be in [1, 100]")
    ordered = sorted(values)
    if not ordered:
        return None
    return ordered[(percentile * len(ordered) + 99) // 100 - 1]


_EVENT_FIELDS = {
    "replay_start": set(),
    "arrival": {"id", "scheduled_ns", "prompt_sha256", "max_tokens", "cache"},
    "admitted": {"id"},
    "token": {"id", "ordinal"},
    "terminal": {"id", "disposition", "reason", "emitted", "output_sha256"},
    "released": {"id"},
    "replay_end": {"dropped"},
}
_OUTCOMES = ("completed", "short", "rejected", "cancelled", "error")
_COMMON = {"schema", "seq", "t_ns", "event"}
_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")


def _uint(value):
    return type(value) is int and value >= 0


def _digest(value):
    return isinstance(value, str) and _DIGEST.fullmatch(value) is not None


def validate_requests(requests: list[dict]) -> dict:
    if not isinstance(requests, list) or not requests:
        raise ValueError("workload requests must be a nonempty array")
    expected = {}
    most_recent = -1
    for request in requests:
        if not isinstance(request, dict) or set(request) != _EVENT_FIELDS["arrival"]:
            raise ValueError("workload request fields")
        request_id, offset = request["id"], request["scheduled_ns"]
        if not isinstance(request_id, str) or not request_id or request_id in expected:
            raise ValueError(f"duplicate or invalid arrival ID: {request_id}")
        if not _uint(offset) or offset < most_recent:
            raise ValueError(f"{request_id}: scheduled time must be nondecreasing")
        if not _uint(request["max_tokens"]) or request["max_tokens"] < 1:
            raise ValueError(f"{request_id}: invalid max_tokens")
        if not _digest(request["prompt_sha256"]):
            raise ValueError(f"{request_id}: invalid prompt_sha256")
        cache = request["cache"]
        if not (cache == {"kind": "empty", "offset": 0} and _uint(cache["offset"])):
            if (not isinstance(cache, dict) or set(cache) != {"kind", "offset", "seed_sha256"}
                    or cache["kind"] != "seeded_prefix" or not _uint(cache["offset"])
                    or cache["offset"] == 0 or not _digest(cache["seed_sha256"])):
                raise ValueError(f"{request_id}: invalid cache identity")
        expected[request_id] = request
        most_recent = offset
    return expected


def _read_replay(records: list[dict], workload: dict) -> dict:
    expected = validate_requests(workload["requests"])
    arrival_order = iter(expected)
    if len(records) < 2 or not all(isinstance(record, dict) for record in records):
        raise ValueError("missing replay records")
    if records[0].get("event") != "replay_start" or records[-1].get("event") != "replay_end":
        raise ValueError("replay start or end missing")
    if not _uint(records[0].get("t_ns")):
        raise ValueError("invalid replay start time")
    start = records[0]["t_ns"]
    previous = start
    requests = {}
    for index, record in enumerate(records):
        event = record.get("event")
        if type(record.get("schema")) is not int or record["schema"] != 1:
            raise ValueError(f"record {index}: unknown schema")
        if not _uint(record.get("seq")) or record["seq"] != index:
            raise ValueError(f"record {index}: nonconsecutive sequence")
        now = record.get("t_ns")
        if not _uint(now) or now < previous:
            raise ValueError(f"record {index}: nonmonotonic time")
        previous = now
        if not isinstance(event, str) or event not in _EVENT_FIELDS or set(record) != _COMMON | _EVENT_FIELDS[event]:
            raise ValueError(f"record {index}: unexpected event fields")
        if event == "replay_start":
            if index != 0:
                raise ValueError("duplicate replay start")
            continue
        if event == "replay_end":
            if not _uint(record["dropped"]) or record["dropped"]:
                raise ValueError("replay dropped records")
            if index != len(records) - 1 or now <= start:
                raise ValueError("invalid replay end time")
            continue
        request_id = record["id"]
        if not isinstance(request_id, str) or request_id not in expected:
            raise ValueError(f"{request_id}: undeclared arrival")
        if event == "arrival":
            if request_id in requests:
                raise ValueError(f"{request_id}: duplicate arrival")
            if request_id != next(arrival_order):
                raise ValueError(f"{request_id}: arrival order differs from the locked trace")
            actual = {key: record[key] for key in _EVENT_FIELDS["arrival"]}
            assert_matched(expected[request_id], actual)
            if now - start < record["scheduled_ns"]:
                raise ValueError(f"{request_id}: arrival time precedes schedule")
            requests[request_id] = {
                "arrival": now, "scheduled": record["scheduled_ns"],
                "admission": None, "tokens": [], "terminal": None, "released": False,
            }
            continue
        request = requests.get(request_id)
        if event == "released":
            if (request is None or request["terminal"] is None or request["admission"] is None
                    or request["released"]):
                raise ValueError(f"{request_id}: invalid reservation release")
            request["released"] = True
            continue
        if request is None or request["terminal"] is not None:
            raise ValueError(f"{request_id}: {event} without live arrival or after terminal")
        if event == "admitted":
            if request["admission"] is not None:
                raise ValueError(f"{request_id}: duplicate admission")
            request["admission"] = now
            continue
        tokens = request["tokens"]
        quota = expected[request_id]["max_tokens"]
        if event == "token":
            if request["admission"] is None:
                raise ValueError(f"{request_id}: emission without admission")
            if not _uint(record["ordinal"]) or record["ordinal"] != len(tokens) + 1:
                raise ValueError(f"{request_id}: nonconsecutive output ordinal")
            if len(tokens) >= quota:
                raise ValueError(f"{request_id}: output exceeds requested count")
            tokens.append(now)
            continue
        disposition = record["disposition"]
        if (disposition not in _OUTCOMES or not _uint(record["emitted"])
                or record["emitted"] != len(tokens) or not _digest(record["output_sha256"])
                or not isinstance(record["reason"], str) or not record["reason"]):
            raise ValueError(f"{request_id}: invalid terminal")
        if disposition == "completed" and (len(tokens) != quota or record["reason"] != "length"):
            raise ValueError(f"{request_id}: invalid length completion")
        if disposition == "rejected" and request["admission"] is not None:
            raise ValueError(f"{request_id}: rejection after admission")
        if disposition == "rejected" and "prompt_lengths" in workload and workload["cap_bytes"] is None:
            raise ValueError(f"{request_id}: uncapped workload has a rejection")
        if disposition == "short" and (len(tokens) == quota or request["admission"] is None):
            raise ValueError(f"{request_id}: invalid short completion")
        request["terminal"] = record
    if requests.keys() != expected.keys():
        raise ValueError(f"missing arrival: {', '.join(expected.keys() - requests.keys())}")
    for request_id, request in requests.items():
        if request["terminal"] is None:
            raise ValueError(f"{request_id}: missing terminal")
    return requests


def replay_capacity(records: list[dict], workload: dict) -> dict:
    """Reconstruct the active ceiling, fence releases and capped rejections."""
    pending = deque()
    active = {}
    reserved = peak_reserved = peak_active = 0
    per_step = defaultdict(set)
    cap = workload["cap_bytes"]
    requests = {row["id"]: row for row in workload["requests"]}
    for record in records:
        event = record["event"]
        if event == "arrival":
            pending.append(record["id"])
        elif event == "admitted" or event == "terminal" and record["disposition"] == "rejected":
            request_id = record["id"]
            if not pending or pending.popleft() != request_id or len(active) >= workload["batch"]:
                raise ValueError(f"{request_id}: invalid FIFO admission or exceeded active ceiling")
            reservation = (workload["prompt_lengths"][request_id] + requests[request_id]["max_tokens"]) * workload["kv_bytes_per_token"]
            must_reject = cap is not None and reserved + reservation > cap
            if event == "admitted":
                if must_reject:
                    raise ValueError(f"{request_id}: admission exceeded reservation cap")
                active[request_id] = reservation
                reserved += reservation
                peak_reserved = max(peak_reserved, reserved)
                peak_active = max(peak_active, len(active))
            elif not must_reject or record["reason"] != "resource_exhausted":
                raise ValueError(f"{request_id}: invalid reservation rejection")
        elif event == "released":
            reserved -= active.pop(record["id"])
        elif event == "token":
            per_step[record["t_ns"]].add(record["id"])
    if active or pending:
        raise ValueError("replay ended with live reservations or unprocessed arrivals")
    return {"max_active": peak_active, "peak_reserved_kv_bytes": peak_reserved,
            "jointly_emitting_steps": sum(len(request_ids) > 1 for request_ids in per_step.values())}


def validate_replay(records: list[dict], workload: dict) -> None:
    _read_replay(records, workload)
    if "prompt_lengths" in workload:
        replay_capacity(records, workload)


def summarize_replay(records: list[dict], workload: dict, slo: dict | None) -> dict:
    requests = _read_replay(records, workload)
    capacity = replay_capacity(records, workload) if "prompt_lengths" in workload else None
    if slo is not None and any(not _uint(slo.get(key)) for key in ("ttft_ns", "p95_itl_ns")):
        raise ValueError("invalid TTFT or P95 ITL SLO")
    counts = Counter({key: 0 for key in _OUTCOMES})
    reasons = Counter()
    qualified = 0
    metrics = {}
    for request_id, request in requests.items():
        arrival, admission = request["arrival"], request["admission"]
        tokens, terminal = request["tokens"], request["terminal"]
        intervals = [end - begin for begin, end in zip(tokens, tokens[1:])]
        ttft = tokens[0] - arrival if tokens else None
        itl = nearest_rank(intervals, 95)
        completed = terminal["disposition"] == "completed"
        qualifies = None if slo is None else (
            completed and itl is not None and ttft <= slo["ttft_ns"] and itl <= slo["p95_itl_ns"]
        )
        qualified += bool(qualifies)
        counts[terminal["disposition"]] += 1
        reasons[terminal["reason"]] += 1
        span = tokens[-1] - tokens[0] if intervals else 0
        metrics[request_id] = {
            "disposition": terminal["disposition"], "reason": terminal["reason"],
            "emitted": len(tokens), "output_sha256": terminal["output_sha256"],
            "arrival_lateness_ns": arrival - records[0]["t_ns"] - request["scheduled"],
            "ttft_ns": ttft, "p95_itl_ns": itl, "itl_ns": intervals,
            "emitted": len(tokens), "disposition": terminal["disposition"],
            "tpot_ns": span / len(intervals) if intervals else None,
            "decode_tokens_per_second": len(intervals) * 1e9 / span if span else None,
            "admission_delay_ns": admission - arrival if admission is not None else None,
            "prefill_to_first_ns": tokens[0] - admission if tokens else None,
            "qualifies": qualifies,
        }
    wall = records[-1]["t_ns"] - records[0]["t_ns"]
    return {
        **counts, "arrivals": len(requests), "by_reason": dict(reasons),
        "qualifying": qualified if slo is not None else None,
        "slo_misses": counts["completed"] - qualified if slo is not None else None,
        "wall_ns": wall, "goodput_rps": qualified * 1e9 / wall if slo is not None else None,
        "requests": metrics, "capacity": capacity,
    }
