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

"""M0.05 route gate.

`select_route` derives A, B or C from measured route rows. A wins when both
routes complete, B wins when A lacks a required pass, and C is the justified
fallback. `validate_closeout` checks the archived package, the candidate
capability matrix, the capacity coverage, the trace references and the pinned
source and dependency identities. A mutation that removes a capacity, swaps
the route, drops a source or capture reference, enables hardware paging under
C, relabels an unavailable row as PASS, or ships the bulky capture is rejected.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

CHECKS = (
    "api-and-ownership",
    "direct-parity",
    "write-isolation",
    "fence-and-reuse",
    "bounded-traffic",
    "trace-attribution",
)
ROUTES = ("A", "B", "metal-control")
STATUSES = ("PASS", "FAIL", "NOT_RUN", "N/A")
CAPACITIES = (8, 512, 8192)
REQUIRED_FILES = (
    "README.md",
    "environment.json",
    "red-evidence.md",
    "sentinels.json",
    "ordering.jsonl",
    "capacity-sweep.jsonl",
    "trace-reference.json",
    "gate.json",
    "capability-matrix.json",
    "probe-A-direct.json",
    "probe-B-direct.json",
    "probe-B-lifetime.json",
    "probe-B-scale.json",
)
REQUIRED_SOURCES = (
    "CMakeLists.txt",
    "spikes/paged_kv/fixture.hpp",
    "spikes/paged_kv/arena.hpp",
    "spikes/paged_kv/arena.cpp",
    "spikes/paged_kv/page_write.metal",
    "spikes/paged_kv/direct_read.metal",
    "spikes/paged_kv/mlx_extension.cpp",
    "spikes/paged_kv/metal_bridge.cpp",
    "spikes/paged_kv/probe_main.cpp",
    "tests/integration/paged_spike.cpp",
    "tests/integration/paged_gate_contract.py",
    "tools/gates/m0_05.py",
)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read {path}: {error}") from error


def _jsonl(path):
    records = []
    try:
        lines = path.read_text().splitlines()
    except OSError as error:
        raise ValueError(f"cannot read {path}: {error}") from error
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as error:
            raise ValueError(f"{path}:{number}: {error}") from error
    return records


def select_route(rows):
    """Return A, B or C from route rows. Raises on duplicate or invalid rows."""
    _require(isinstance(rows, list), "rows must be a list")
    seen = {}
    for row in rows:
        _require(isinstance(row, dict), "each row must be an object")
        route = row.get("route")
        check = row.get("id")
        _require(route in ROUTES, f"unknown route {route!r}")
        if route == "metal-control":
            continue
        _require(check in CHECKS, f"unknown check {check!r}")
        key = (route, check)
        _require(key not in seen, f"duplicate row {route}/{check}")
        _require(
            row.get("status") in STATUSES,
            f"invalid status {row.get('status')!r} for {route}/{check}",
        )
        seen[key] = row

    eligible = {}
    for route in ("A", "B"):
        route_rows = [seen.get((route, check)) for check in CHECKS]
        if any(row is None for row in route_rows):
            continue
        targets = {row.get("target") for row in route_rows}
        if len(targets) != 1 or None in targets:
            continue
        if all(row.get("status") == "PASS" for row in route_rows):
            eligible[route] = next(iter(targets))
    if "A" in eligible:
        return "A"
    if "B" in eligible:
        return "B"
    return "C"


def _evidence_row(package, reference):
    _require(isinstance(reference, str) and reference, "empty evidence reference")
    path, _, row_id = reference.partition("#")
    _require(path and row_id, f"evidence {reference!r} must be file.json#row-id")
    payload = _load_json(package / path)
    rows = payload.get("rows", [])
    matches = [row for row in rows if row.get("id") == row_id]
    _require(
        len(matches) == 1,
        f"evidence {reference!r} must resolve to exactly one row",
    )
    return payload, matches[0]


def _validate_rows(package, rows):
    seen = set()
    for row in rows:
        route = row.get("route")
        check = row.get("id")
        status = row.get("status")
        _require(route in ROUTES, f"unknown route {route!r}")
        _require(check in CHECKS, f"unknown check {check!r}")
        _require(status in STATUSES, f"invalid status {status!r}")
        _require(
            isinstance(row.get("target"), str) and row["target"],
            f"missing target for {route}/{check}",
        )
        if route != "metal-control":
            key = (route, check)
            _require(key not in seen, f"duplicate row {route}/{check}")
            seen.add(key)
        if status in ("FAIL", "NOT_RUN", "N/A"):
            _require(
                isinstance(row.get("reason"), str) and row["reason"].strip(),
                f"{route}/{check} {status} needs a reason",
            )
        payload, evidence = _evidence_row(package, row.get("evidence"))
        _require(
            evidence.get("status") == status,
            f"evidence status {evidence.get('status')!r} does not match "
            f"gate status {status!r} for {route}/{check}",
        )
        _require(
            payload.get("route") == route,
            f"evidence route {payload.get('route')!r} does not match "
            f"{route!r} for {check}",
        )


def _validate_capacity_sweep(path):
    records = _jsonl(path)
    _require(records, "capacity sweep is empty")
    grouped = {}
    for record in records:
        route = record.get("route")
        capacity = record.get("capacity")
        _require(route in ("B", "metal-control"), f"bad sweep route {route!r}")
        _require(capacity in CAPACITIES, f"bad sweep capacity {capacity!r}")
        grouped.setdefault((route, capacity), []).append(record)

    for route in ("B", "metal-control"):
        for capacity in CAPACITIES:
            samples = grouped.get((route, capacity))
            if samples is None:
                if route == "metal-control":
                    raise ValueError(f"missing control samples at capacity {capacity}")
                continue
            _require(
                len(samples) >= 10,
                f"{route} capacity {capacity} has only {len(samples)} samples",
            )
            expected_bridge = 64 if route == "B" else 0
            metadata = {sample.get("metadata_bytes") for sample in samples}
            scratch = {sample.get("scratch_bytes") for sample in samples}
            wrapper = {sample.get("bridge_wrapper_bytes", 0) for sample in samples}
            _require(
                len(metadata) == 1,
                f"{route} capacity {capacity} metadata is not constant",
            )
            _require(
                len(scratch) == 1,
                f"{route} capacity {capacity} scratch is not constant",
            )
            _require(
                len(wrapper) == 1,
                f"{route} capacity {capacity} bridge wrapper is not constant",
            )
            for sample in samples:
                _require(
                    sample.get("scatter_bytes") == 32,
                    f"{route} capacity {capacity} scatter is not 32 bytes",
                )
                _require(
                    sample.get("bridge_bytes") == expected_bridge,
                    f"{route} capacity {capacity} bridge bytes are not "
                    f"{expected_bridge}",
                )
                for field in ("host_transfer_bytes", "gather_bytes", "clone_bytes"):
                    _require(
                        sample.get(field) == 0,
                        f"{route} capacity {capacity} {field} is not zero",
                    )
                _require(
                    sample.get("completion_observed") is True,
                    f"{route} capacity {capacity} lacks a completion observation",
                )
            if route == "B":
                _require(
                    wrapper == {16384},
                    f"B capacity {capacity} wrapper allocation is not constant",
                )
    for capacity in CAPACITIES:
        _require(
            ("B", capacity) in grouped,
            f"route B is missing capacity {capacity}",
        )


def _validate_trace_reference(path):
    payload = _load_json(path)
    captures = payload.get("captures")
    _require(isinstance(captures, list) and captures, "no capture references")
    capacities = set()
    for capture in captures:
        capacity = capture.get("capacity")
        _require(capacity in CAPACITIES, f"bad capture capacity {capacity!r}")
        capacities.add(capacity)
        _require(
            capture.get("kernel_labels_found") is True,
            f"capture capacity {capacity} has no readable attribution",
        )
        _require(
            isinstance(capture.get("bytes"), int) and capture["bytes"] > 0,
            f"capture capacity {capacity} records no payload",
        )
        _require(
            isinstance(capture.get("bundle_sha256"), str)
            and len(capture["bundle_sha256"]) == 64,
            f"capture capacity {capacity} lacks a bundle digest",
        )
        where = capture.get("path", "")
        _require("build/" in where, f"capture capacity {capacity} is not under build/")
        _require(
            ".gputrace" in where,
            f"capture capacity {capacity} is not a gputrace bundle",
        )
    _require(capacities == set(CAPACITIES), "capture capacities are incomplete")


def _validate_environment(package, gate):
    environment = _load_json(package / "environment.json")
    _require(
        environment.get("revision") == gate.get("revision"),
        "environment revision does not match the gate",
    )
    _require(
        environment.get("target", {}).get("id") == gate.get("target"),
        "environment target does not match the gate",
    )
    repo_root = REPO_ROOT
    sources = environment.get("sources")
    _require(isinstance(sources, list) and sources, "no source references")
    recorded = {}
    for entry in sources:
        relative = entry.get("path")
        digest = entry.get("sha256")
        _require(
            relative in REQUIRED_SOURCES,
            f"unexpected source reference {relative!r}",
        )
        _require(
            relative not in recorded,
            f"duplicate source reference {relative!r}",
        )
        target = repo_root / relative
        _require(target.is_file(), f"missing source {relative}")
        _require(
            _sha256(target) == digest,
            f"source digest mismatch for {relative}",
        )
        recorded[relative] = digest
    missing = sorted(set(REQUIRED_SOURCES) - set(recorded))
    _require(not missing, f"missing source references: {missing}")

    lock = _load_json(repo_root / "cmake" / "dependencies.lock.json")
    lock_entry = next(
        (entry for entry in lock.get("dependencies", []) if entry.get("name") == "mlx"),
        None,
    )
    _require(lock_entry is not None, "dependency lock has no mlx entry")
    recorded_lock = environment.get("dependencies_lock", {})
    _require(
        recorded_lock.get("sha256") == _sha256(repo_root / "cmake" / "dependencies.lock.json"),
        "dependency lock digest mismatch",
    )
    mlx = environment.get("dependencies", {}).get("mlx", {})
    _require(
        mlx.get("commit") == lock_entry.get("commit"),
        "MLX commit does not match the dependency lock",
    )
    _require(
        mlx.get("library_sha256") == lock_entry.get("library_sha256"),
        "libmlx digest does not match the dependency lock",
    )
    _require(
        mlx.get("metallib_sha256") == lock_entry.get("metallib_sha256"),
        "mlx.metallib digest does not match the dependency lock",
    )
    return environment


def _validate_capability_matrix(package, gate):
    matrix = _load_json(package / "capability-matrix.json")
    for field in (
        "paging_route",
        "selected_cache",
        "hardware_paging_enabled",
        "m4_physical_eligible",
        "mock_paging_allowed",
    ):
        _require(field in matrix, f"capability matrix has no {field}")
    _require(
        matrix["paging_route"] == gate.get("selected_route"),
        "capability matrix route does not match the gate",
    )
    _require(
        matrix["selected_cache"] == "dense",
        "dense must remain the selected cache at M0.05",
    )
    _require(
        matrix["hardware_paging_enabled"] is False,
        "hardware paging must be disabled at M0.05",
    )
    if gate["selected_route"] in ("A", "B"):
        _require(
            matrix["m4_physical_eligible"] is True,
            "A/B must mark physical M4 work eligible",
        )
        _require(
            matrix["mock_paging_allowed"] is True,
            "mock paging remains allowed on A/B",
        )
    else:
        _require(
            matrix["m4_physical_eligible"] is False,
            "route C must block physical M4 work",
        )
        _require(
            matrix["mock_paging_allowed"] is True,
            "route C keeps mock paging allowed",
        )
    _require(
        matrix.get("target") == gate.get("target"),
        "capability matrix target does not match the gate",
    )


def _validate_sentinels(package):
    sentinels = _load_json(package / "sentinels.json")
    _require(sentinels.get("capacity") == 8, "sentinels capacity is not 8")
    _require(sentinels.get("page_stride") == 544, "page stride is not 544")
    _require(
        sentinels.get("a_position_32", {}).get("v", [None])[0] == 1,
        "A position 32 does not read page 1",
    )
    _require(
        sentinels.get("b_position_32", {}).get("v", [None])[0] == 7,
        "B position 32 does not read page 7",
    )
    _require(
        len(sentinels.get("changed_words", [])) == 8,
        "the append changed a word count other than eight",
    )
    _require(sentinels.get("guards_intact") is True, "guards were not intact")


def _validate_red_evidence(package):
    text = (package / "red-evidence.md").read_text()
    _require("expected 1, observed 2" in text, "portable red evidence is missing")
    _require("write disabled" in text, "device write-disabled evidence is missing")
    _require("attention-a-new" in text, "device parity red evidence is missing")


def validate_closeout(package):
    package = Path(package)
    _require(package.is_dir(), f"{package} is not a directory")
    for name in REQUIRED_FILES:
        _require((package / name).is_file(), f"missing package file {name}")
    for path in package.rglob("*"):
        _require(
            ".gputrace" not in path.name,
            f"bulky capture payload must not be committed: {path}",
        )

    gate = _load_json(package / "gate.json")
    _require(gate.get("work_package") == "M0.05", "wrong work package")
    _require(gate.get("decision") == "PASS", "the decision is not PASS")
    _require(
        gate.get("selected_route") in ("A", "B", "C"),
        "selected_route is invalid",
    )
    _require(isinstance(gate.get("target"), str), "gate target is missing")
    _require(isinstance(gate.get("revision"), str), "gate revision is missing")
    rows = gate.get("rows")
    _require(isinstance(rows, list) and rows, "gate rows are missing")
    _validate_rows(package, rows)
    selected = select_route(rows)
    _require(
        selected == gate["selected_route"],
        f"selected route {gate['selected_route']} does not follow from evidence "
        f"({selected})",
    )
    if selected == "B":
        api_payload, api_row = _evidence_row(
            package,
            next(
                row["evidence"]
                for row in rows
                if row["route"] == "B" and row["id"] == "api-and-ownership"
            ),
        )
        detail = api_row.get("detail", "")
        _require("bytes-no-copy" in detail, "B lacks the producer no-copy evidence")
        _require("make_buffer" in detail, "B lacks the consumer make_buffer evidence")
        _require("released" in detail, "B lacks the wrapper-release evidence")
        _require(api_payload.get("status") == "PASS", "B api preflight is not PASS")

    _validate_environment(package, gate)
    _validate_capability_matrix(package, gate)
    _validate_capacity_sweep(package / "capacity-sweep.jsonl")
    if selected in ("A", "B"):
        _validate_trace_reference(package / "trace-reference.json")
    _validate_sentinels(package)
    _validate_red_evidence(package)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Validate the M0.05 route gate")
    parser.add_argument("--package", required=True, help="artifacts/M0/M0.05")
    arguments = parser.parse_args(argv)
    try:
        validate_closeout(Path(arguments.package))
    except ValueError as error:
        print(f"M0.05 gate: FAIL: {error}", file=sys.stderr)
        return 1
    print("M0.05 gate: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
