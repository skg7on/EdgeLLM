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

"""M0.06 contract catalog and gate validator.

The catalog maps all 48 work packages to their prerequisites, owners,
acceptance IDs, evidence directories and release profiles. `evaluate_candidate`
accepts a candidate only when every acceptance row required by the selected
profile and milestone is PASS on the declared target and resolves to a real
receipt. `build_rollup` aggregates the six M0 package gates into
`artifacts/M0/gate.json` after rechecking the M0.01-M0.05 evidence sources.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

STATUSES = ("PASS", "FAIL", "NOT_RUN", "N/A")
M0_PACKAGES = ("M0.01", "M0.02", "M0.03", "M0.04", "M0.05", "M0.06")
M0_06_REQUIRED_ROWS = (
    "abi-c11", "abi-cpp", "mock-events", "catalog", "route-c-fixture",
    "gate-contract", "linux-arm64",
)
EXPECTED_IDS = (
    [f"M0.{index:02d}" for index in range(1, 7)]
    + [f"M1.{index:02d}" for index in range(1, 8)]
    + [f"M2.{index:02d}" for index in range(1, 7)]
    + [f"M3.{index:02d}" for index in range(1, 7)]
    + [f"M4.{index:02d}" for index in range(1, 7)]
    + [f"M5.{index:02d}" for index in range(1, 7)]
    + [f"M6.{index:02d}" for index in range(1, 6)]
    + [f"M7.{index:02d}" for index in range(1, 7)]
)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _load_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read {path}: {error}") from error


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_catalog(path):
    return _load_json(path)


def _resolve_set(value, sets, field, package_id):
    if isinstance(value, str):
        _require(value in sets, f"{package_id} has unknown {field} set {value!r}")
        return list(sets[value])
    _require(isinstance(value, list), f"{package_id} {field} is not a list")
    return list(value)


def _profiles(package, catalog):
    return _resolve_set(
        package["profiles"], catalog["profile_sets"], "profile", package["id"]
    )


def _targets(package, catalog):
    return _resolve_set(
        package["targets"], catalog["target_sets"], "target", package["id"]
    )


def validate_catalog(catalog):
    _require(catalog.get("schema") == 1, "catalog schema is not 1")
    profiles = catalog.get("release_profiles")
    _require(isinstance(profiles, list) and len(profiles) == 5,
             "catalog must declare five release profiles")
    profile_sets = catalog.get("profile_sets")
    target_sets = catalog.get("target_sets")
    _require(isinstance(profile_sets, dict), "profile_sets is missing")
    _require(isinstance(target_sets, dict), "target_sets is missing")
    for name in ("all", "dense", "paged", "spec", "vendor"):
        _require(name in profile_sets, f"profile set {name} is missing")
        _require(set(profile_sets[name]) <= set(profiles),
                 f"profile set {name} has an unknown profile")
    for name in ("mac", "portable"):
        _require(name in target_sets, f"target set {name} is missing")

    packages = catalog.get("work_packages")
    _require(isinstance(packages, list), "work_packages is not a list")
    _require(len(packages) == 48, f"expected 48 packages, got {len(packages)}")
    ids = [package.get("id") for package in packages]
    _require(len(set(ids)) == 48, "duplicate work-package ID")
    _require(set(ids) == set(EXPECTED_IDS), "work-package ID set is incomplete")

    acceptance = []
    for package in packages:
        package_id = package["id"]
        _require(package.get("title"), f"{package_id} has no title")
        owners = package.get("owners")
        _require(isinstance(owners, list) and owners,
                 f"{package_id} has no owners")
        _require(set(owners) <= {"A", "B", "C"},
                 f"{package_id} has an unknown owner")
        requires = package.get("requires")
        _require(isinstance(requires, list), f"{package_id} has no requires list")
        _require(package_id not in requires, f"{package_id} requires itself")
        package_acceptance = package.get("acceptance")
        _require(isinstance(package_acceptance, list) and package_acceptance,
                 f"{package_id} has no acceptance IDs")
        acceptance.extend(package_acceptance)
        _require(package.get("evidence") ==
                 f"artifacts/{package_id.split('.')[0]}/{package_id}/",
                 f"{package_id} evidence path is not canonical")
        resolved_profiles = _profiles(package, catalog)
        _require(set(resolved_profiles) <= set(profiles),
                 f"{package_id} has an unknown profile")
        resolved_targets = _targets(package, catalog)
        _require(set(resolved_targets) <= set().union(*target_sets.values()),
                 f"{package_id} has an unknown target")
        for dependency in requires:
            _require(dependency in ids,
                     f"{package_id} requires unknown {dependency}")
        for dependency, reason in package.get("conditional_requires", {}).items():
            _require(dependency in ids,
                     f"{package_id} conditionally requires unknown {dependency}")
            _require(isinstance(reason, str) and reason.strip(),
                     f"{package_id} conditional requirement has no reason")
    _require(len(set(acceptance)) == len(acceptance),
             "duplicate acceptance ID")

    graph = {
        package["id"]: set(package["requires"])
        | set(package.get("conditional_requires", {}))
        for package in packages
    }
    state = {}

    def visit(node, stack):
        if state.get(node) == 1:
            raise ValueError("dependency cycle: " + " -> ".join(stack + [node]))
        if state.get(node) == 2:
            return
        state[node] = 1
        for dependency in sorted(graph[node]):
            visit(dependency, stack + [node])
        state[node] = 2

    for node in sorted(graph):
        visit(node, [])


def _resolve_evidence(evidence_root, reference, row, package_dir=None,
                      require_row=False, gate_path=None):
    _require(isinstance(reference, str) and reference,
             "empty evidence reference")
    path_text, separator, row_id = reference.partition("#")
    _require(path_text, f"evidence {reference!r} has no path")
    candidates = []
    if package_dir is not None:
        candidates.append(Path(package_dir) / path_text)
    candidates.append(Path(evidence_root) / path_text)
    target = next((path for path in candidates if path.is_file()), None)
    _require(target is not None, f"missing evidence file {path_text}")
    if gate_path is not None:
        _require(target.resolve() != Path(gate_path).resolve(),
                 f"evidence {reference!r} cites the gate file itself")
    if not separator:
        _require(not require_row,
                 f"evidence {reference!r} is missing a row receipt")
        return None, None
    _require(row_id, f"evidence {reference!r} has an empty row ID")
    payload = _load_json(target)
    rows = payload.get("rows", [])
    matches = [entry for entry in rows if entry.get("id") == row_id]
    _require(len(matches) == 1,
             f"evidence {reference!r} must resolve to exactly one row")
    evidence = matches[0]
    _require(evidence.get("status") == row.get("status"),
             f"evidence status {evidence.get('status')!r} does not match "
             f"gate status {row.get('status')!r} for {reference!r}")
    _require(evidence.get("target") == row.get("target"),
             f"evidence target {evidence.get('target')!r} does not match "
             f"gate target {row.get('target')!r} for {reference!r}")
    return payload, evidence


def evaluate_candidate(catalog, candidate, *, profile, milestone=None,
                       evidence_root=REPO_ROOT):
    validate_catalog(catalog)
    profiles = catalog["release_profiles"]
    _require(profile in profiles, f"unknown release profile {profile!r}")
    _require(candidate.get("profile") == profile,
             f"candidate profile {candidate.get('profile')!r} does not match "
             f"{profile!r}")
    target = candidate.get("target")
    _require(isinstance(target, str) and target, "candidate target is missing")
    known_targets = set().union(*catalog["target_sets"].values())
    _require(target in known_targets,
             f"candidate target {target!r} is not a declared target")

    packages = [
        package for package in catalog["work_packages"]
        if profile in _profiles(package, catalog)
        and (milestone is None
             or package["id"].startswith(milestone + "."))
    ]
    for package in packages:
        _require(target in _targets(package, catalog),
                 f"{package['id']} does not support target {target!r}")
    required = {
        (package["id"], acceptance)
        for package in packages
        for acceptance in package["acceptance"]
    }

    seen = {}
    for row in candidate.get("rows", []):
        key = (row.get("package"), row.get("acceptance"))
        _require(key[0] and key[1], f"candidate row lacks a key: {row!r}")
        _require(key not in seen, f"duplicate candidate row {key}")
        seen[key] = row

    missing = sorted(required - set(seen))
    if missing:
        package_id, acceptance_id = missing[0]
        raise ValueError(
            f"missing required receipt: {package_id} {acceptance_id}")

    for key in sorted(required):
        row = seen[key]
        status = row.get("status")
        _require(status in STATUSES, f"{key[0]} {key[1]} has bad status {status!r}")
        if status != "PASS":
            raise ValueError(
                f"{key[0]} {key[1]} is {status}, not PASS: "
                f"{row.get('reason', '')}")
        _require(row.get("target") == target,
                 f"{key[0]} {key[1]} ran on {row.get('target')!r}, "
                 f"expected {target}")
        _, evidence = _resolve_evidence(
            evidence_root, row.get("evidence"), row, require_row=True)
        _require(evidence.get("id") == key[1],
                 f"evidence for {key[0]} {key[1]} resolves to row "
                 f"{evidence.get('id')!r}")

    paging = candidate.get("paging", {})
    documented_route = None
    m005 = seen.get(("M0.05", "T-M0-05"))
    if m005 is not None:
        _, evidence = _resolve_evidence(
            evidence_root, m005.get("evidence"), m005, require_row=True)
        documented_route = evidence.get("decision")
        _require(documented_route in ("A", "B", "C"),
                 "route C decision is not documented in M0.05 evidence")
    declared_route = paging.get("selected_route")
    if declared_route is not None:
        _require(documented_route is not None,
                 f"candidate declares route {declared_route!r} but M0.05 "
                 f"evidence is absent")
        _require(declared_route == documented_route,
                 f"candidate route {declared_route!r} does not match "
                 f"documented route {documented_route!r}")
    if documented_route == "C":
        _require(paging.get("hardware_paging_enabled") is False,
                 "route C cannot enable hardware paging")

    return {
        "decision": "PASS",
        "profile": profile,
        "target": target,
        "packages": len(packages),
        "acceptance_ids": len(required),
    }


def _package_checks(package, repo_root):
    if package == "M0.01":
        environment = _load_json(repo_root / "artifacts/M0/M0.01/environment.json")
        _require(environment.get("package_status") == "verified",
                 "M0.01 package is not verified")
        for target in ("macos-arm64", "linux-arm64"):
            _require(environment["targets"][target]["status"] == "PASS",
                     f"M0.01 {target} is not PASS")
    elif package == "M0.02":
        matrix = _load_json(repo_root / "artifacts/M0/mlx_api_matrix.json")
        statuses = [row.get("status") for row in matrix.get("rows", [])]
        _require(statuses.count("PASS") >= 95,
                 "M0.02 has fewer than 95 passing rows")
        _require(statuses.count("FAIL") == 0, "M0.02 has a failing row")
    elif package == "M0.03":
        results = _load_json(
            repo_root / "artifacts/M0/M0.03/real_model_results.json")
        _require(results.get("status") == "PASS",
                 "M0.03 real-model status is not PASS")
        digests = _load_json(
            repo_root / "artifacts/M0/M0.03/fixture_digests.json")
        for key in ("fixture_sha256", "tokenizer_sha256", "weight_sha256"):
            _require(digests["digests"].get(key),
                     f"M0.03 digest {key} is missing")
    elif package == "M0.04":
        total = 0
        for name in ("interactive", "mixed", "prefix", "pressure"):
            lock = _load_json(repo_root / f"configs/bench/locks/{name}.json")
            cohorts = lock.get("cohorts", {})
            _require(cohorts, f"M0.04 {name} lock has no cohorts")
            for cohort in cohorts.values():
                _require(cohort.get("workload_sha256"),
                         f"M0.04 {name} cohort lacks a workload digest")
                _require(cohort.get("slo", {}).get("slo_sha256"),
                         f"M0.04 {name} cohort lacks an SLO digest")
                total += 1
        _require(total == 12, f"M0.04 has {total} cohorts, expected 12")
    elif package == "M0.05":
        from tools.gates import m0_05

        m0_05.validate_closeout(repo_root / "artifacts/M0/M0.05")
    elif package == "M0.06":
        gate = _load_json(repo_root / "artifacts/M0/M0.06/gate.json")
        _require(gate.get("decision") == "PASS",
                 "M0.06 decision is not PASS")
        required_rows = {
            row.get("id"): row for row in gate.get("rows", [])
            if row.get("required", True)
        }
        _require(set(required_rows) == set(M0_06_REQUIRED_ROWS),
                 "M0.06 required rows are incomplete")
        for row_id in M0_06_REQUIRED_ROWS:
            _require(required_rows[row_id].get("status") == "PASS",
                     f"M0.06 {row_id} is not PASS")
    else:
        raise ValueError(f"no M0 package check for {package}")


def build_rollup(catalog, repo_root, revision, *, write=True, out=None):
    validate_catalog(catalog)
    repo_root = Path(repo_root)
    package_by_id = {
        package["id"]: package for package in catalog["work_packages"]
    }
    rows = []
    package_gates = []
    for package in M0_PACKAGES:
        gate_path = repo_root / "artifacts/M0" / package / "gate.json"
        gate = _load_json(gate_path)
        _require(gate.get("work_package") == package,
                 f"{gate_path} names {gate.get('work_package')!r}")
        _require(gate.get("decision") == "PASS",
                 f"{package} decision is {gate.get('decision')!r}")
        _package_checks(package, repo_root)
        selected_route = gate.get("selected_route")
        gate_rows = gate.get("rows", [])
        if package == "M0.05":
            _require(selected_route in ("A", "B", "C"),
                     f"{package} selected_route is {selected_route!r}")
            _require(any(row.get("route") == selected_route
                         for row in gate_rows),
                     f"{package} has no row for selected route "
                     f"{selected_route!r}")
        allowed_targets = _targets(package_by_id[package], catalog)
        for row in gate_rows:
            _require(row.get("target") in allowed_targets,
                     f"{package} {row.get('id')} target "
                     f"{row.get('target')!r} is not allowed")
            _require(row.get("status") in STATUSES,
                     f"{package} {row.get('id')} has bad status")
            if package == "M0.05":
                required = row.get("route") == selected_route
            else:
                required = row.get("required", True)
            if required and row.get("status") != "PASS":
                raise ValueError(
                    f"{package} {row.get('id')} is {row.get('status')}")
            _resolve_evidence(
                repo_root, row.get("evidence"), row,
                package_dir=gate_path.parent, require_row=False,
                gate_path=gate_path)
            suffix = row.get("id")
            if package == "M0.05":
                suffix = f"{row.get('route')}.{suffix}"
            rows.append({
                "id": f"{package}.{suffix}",
                "work_package": package,
                "target": row.get("target"),
                "status": row.get("status"),
                "required": required,
                "evidence": row.get("evidence"),
                "source_gate": str(gate_path.relative_to(repo_root)),
            })
        package_gates.append({
            "work_package": package,
            "path": str(gate_path.relative_to(repo_root)),
            "sha256": _sha256(gate_path),
            "decision": gate.get("decision"),
        })

    row_ids = [row["id"] for row in rows]
    _require(len(set(row_ids)) == len(row_ids), "duplicate rollup row")

    payload = {
        "schema": 1,
        "milestone": "M0",
        "decision": "PASS",
        "target": "apple-m5",
        "revision": revision,
        "generated": "2026-12-05",
        "catalog": {
            "path": "configs/gates/v0.1.json",
            "sha256": _sha256(repo_root / "configs/gates/v0.1.json"),
        },
        "package_gates": package_gates,
        "profiles": {
            "dense-stable": {
                "status": "PASS",
                "reason": "M0 build, fixtures, benchmark, contracts and the "
                          "paging decision passed on the declared target.",
            },
            "paged-stable": {
                "status": "NOT_RUN",
                "reason": "M4 physical qualification has not been attempted.",
            },
            "paged-experimental": {
                "status": "NOT_RUN",
                "reason": "Route B is eligible for M4; no paged gate is "
                          "claimed at M0.",
            },
            "spec-experimental": {
                "status": "NOT_RUN",
                "reason": "The M6.05 speculation gate has not been attempted.",
            },
            "vendor-ready": {
                "status": "NOT_RUN",
                "reason": "The public v1 ABI is not frozen until M6.",
            },
        },
        "handoffs": [
            {"from": "M0.01", "to": ["M1"], "decision": "PASS"},
            {"from": "M0.02", "to": ["M1", "M2"], "decision": "PASS"},
            {"from": "M0.03", "to": ["M1"], "decision": "PASS"},
            {"from": "M0.04", "to": ["M3", "M5", "M7"], "decision": "PASS"},
            {"from": "M0.05", "to": ["M4"], "decision": "PASS"},
            {"from": "M0.06", "to": ["M2", "M6"], "decision": "PASS"},
        ],
        "rows": rows,
    }
    if write:
        destination = Path(out) if out is not None else (
            repo_root / "artifacts/M0/gate.json")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser(description="Validate the M0.06 gate catalog")
    subparsers = parser.add_subparsers(dest="command", required=True)

    catalog_parser = subparsers.add_parser("catalog")
    catalog_parser.add_argument(
        "--catalog", type=Path,
        default=REPO_ROOT / "configs/gates/v0.1.json")

    evaluate_parser = subparsers.add_parser("evaluate")
    evaluate_parser.add_argument(
        "--catalog", type=Path,
        default=REPO_ROOT / "configs/gates/v0.1.json")
    evaluate_parser.add_argument("--candidate", type=Path, required=True)
    evaluate_parser.add_argument("--profile", required=True)
    evaluate_parser.add_argument("--milestone")

    rollup_parser = subparsers.add_parser("rollup")
    rollup_parser.add_argument(
        "--catalog", type=Path,
        default=REPO_ROOT / "configs/gates/v0.1.json")
    rollup_parser.add_argument("--revision", required=True)
    rollup_parser.add_argument(
        "--out", type=Path, default=REPO_ROOT / "artifacts/M0/gate.json")

    arguments = parser.parse_args(argv)
    try:
        catalog = load_catalog(arguments.catalog)
        if arguments.command == "catalog":
            validate_catalog(catalog)
            print("catalog: PASS")
        elif arguments.command == "evaluate":
            candidate = _load_json(arguments.candidate)
            result = evaluate_candidate(
                catalog, candidate, profile=arguments.profile,
                milestone=arguments.milestone)
            print(json.dumps(result, indent=2))
        else:
            payload = build_rollup(
                catalog, REPO_ROOT, arguments.revision, out=arguments.out)
            print(f"rollup: PASS ({len(payload['rows'])} rows) -> "
                  f"{arguments.out}")
    except ValueError as error:
        print(f"validate: FAIL: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
