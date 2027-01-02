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

"""Deterministic M2 gate rollup.

`build_gate(inputs, repo_root)` validates the per-target run summaries and
predecessor package rows, then produces the milestone decision:

  * FAIL dominates missing coverage; a required failure blocks the claim.
  * Missing native hardware or unexecuted required rows are NOT_RUN, never PASS.
  * M1.07 optional performance failures and M2.05 pending nightly history are
    preserved as optional rows without blocking the M2.06 decision.
  * Qwen2.5 and Qwen3 have separate decisions; Qwen3 failure blocks Qwen3 and
    the combined two-model claim.
"""

import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "check_m206", _REPO / "ci" / "check-m206.py")
check_m206 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check_m206)

PORTABLE_CASES = check_m206.PORTABLE_CASES
MLX_CASES = check_m206.MLX_CASES
ENGINE_CASES = check_m206.ENGINE_CASES
EXPECTED_BACKENDS = check_m206.EXPECTED_BACKENDS
EXPECTED_LOCKS = check_m206.EXPECTED_LOCKS

REQUIRED_PRESETS = {
    "linux-arm64": [
        "linux-arm64-debug",
        "linux-arm64-release",
        "linux-arm64-asan",
        "linux-arm64-tsan",
    ],
    "macos-arm64": ["macos-arm64-debug", "macos-arm64-release"],
}
REQUIRED_PREDECESSORS = ["M2.01", "M2.02", "M2.03", "M2.04", "M2.05"]
STATUSES = {"PASS", "FAIL", "NOT_RUN", "N/A"}
SANITIZER_EXPECTED = {
    "linux-arm64-asan": "asan+ubsan",
    "linux-arm64-tsan": "tsan",
}


class ValidationError(Exception):
    pass


def expect(condition, message):
    if not condition:
        raise ValidationError(message)


def _preset_target(preset):
    if preset.startswith("linux-arm64-"):
        return "linux-arm64", False
    if preset.startswith("macos-arm64-"):
        return "macos-arm64", True
    raise ValidationError("unknown preset " + preset)


def _require_hex40(value, label):
    expect(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{40}", value),
           label + ": expected a 40-hex commit")
    return value


def _validate_inputs(inputs, code_revision, repo_root):
    entries = inputs.get("inputs")
    expect(isinstance(entries, list) and entries,
           "gate inputs: missing input records")
    for entry in entries:
        expect(isinstance(entry, dict), "gate inputs: malformed input record")
        path = entry.get("path")
        expect(isinstance(path, str) and path and not path.startswith("/") and
               ".." not in Path(path).parts,
               "gate inputs: unsafe input path " + str(path))
        resolved = Path(repo_root) / path
        expect(resolved.is_file(), "gate inputs: missing input file " + path)
        expect(entry.get("sha256") == check_m206.sha256_file(resolved),
               "gate inputs: digest mismatch for " + path)
        expect(entry.get("tested_sha") == code_revision,
               "gate inputs: wrong tested head for " + path)
        expect(entry.get("target") in REQUIRED_PRESETS,
               "gate inputs: unknown target for " + path)
        expect(entry.get("status") in STATUSES,
               "gate inputs: invalid status for " + path)
        expect(isinstance(entry.get("command"), str) and entry["command"],
               "gate inputs: missing command for " + path)


def _validate_run(run, code_revision):
    expect(isinstance(run, dict), "run: expected an object")
    preset = run.get("preset")
    target, mlx = _preset_target(preset)
    expect(run.get("target") == target,
           preset + ": target mismatch")
    expect(run.get("mlx_enabled") is mlx,
           preset + ": MLX flag mismatch")
    expect(run.get("tested_sha") == code_revision or
           run.get("tested_commit") == code_revision,
           preset + ": tested commit does not match the candidate head")
    expect(isinstance(run.get("device_id"), str) and run["device_id"],
           preset + ": missing device identity")
    sanitizer = run.get("sanitizer", "none")
    expect(isinstance(sanitizer, str), preset + ": malformed sanitizer")
    expect(not ("asan" in sanitizer and "tsan" in sanitizer),
           preset + ": combined sanitizer evidence is not accepted")
    if preset in SANITIZER_EXPECTED:
        expect(sanitizer == SANITIZER_EXPECTED[preset],
               preset + ": wrong sanitizer identity " + sanitizer)
    else:
        expect(sanitizer == "none",
               preset + ": unexpected sanitizer " + sanitizer)
    return preset, target, mlx


def _case_backend_ok(case, case_summary):
    expected = EXPECTED_BACKENDS.get(case)
    if expected is None:
        return True
    return case_summary.get("backend") == expected


def _case_row_status(case, preset, run, case_summary, expected_case_set):
    preset_name = run["preset"]
    if run.get("closure_ok") is not True:
        return "FAIL", preset_name + ": dependency closure absent"
    if case not in expected_case_set:
        return "FAIL", preset_name + ": unexpected case " + case
    if case_summary is None:
        return "NOT_RUN", preset_name + ": " + case + " result missing"
    status = case_summary.get("status")
    if status == "PASS":
        if not _case_backend_ok(case, case_summary):
            return "FAIL", preset_name + ": substituted backend " + str(
                case_summary.get("backend"))
        result = case_summary.get("result", {})
        if case in ENGINE_CASES:
            if result.get("terminal_count") != 1:
                return "FAIL", preset_name + ": missing terminal"
            if result.get("live_handles") != 0 or result.get(
                    "outstanding_leases", 0) != 0:
                return "FAIL", preset_name + ": lingering lease"
        return "PASS", ""
    if status == "FAIL":
        return "FAIL", preset_name + ": execution failure"
    if status in ("NOT_RUN", "SKIPPED", None):
        return "NOT_RUN", preset_name + ": required case not executed (" + str(status) + ")"
    return "FAIL", preset_name + ": unknown case status " + str(status)


def _aggregate(rows):
    if any(row["status"] == "FAIL" for row in rows):
        return "FAIL"
    if any(row["status"] != "PASS" for row in rows):
        return "NOT_RUN"
    return "PASS"


def _derive_package_status(rows):
    required = [row for row in rows if not row.get("optional", False)]
    if any(row["status"] == "FAIL" for row in required):
        return "FAIL"
    if any(row["status"] == "NOT_RUN" for row in required):
        return "NOT_RUN"
    if any(row["status"] == "N/A" for row in required):
        return "NOT_RUN"
    return "PASS"


def build_gate(inputs, repo_root=None):
    repo_root = Path(repo_root) if repo_root is not None else _REPO
    expect(isinstance(inputs, dict), "gate inputs: expected an object")
    expect(inputs.get("schema") == 1, "gate inputs: wrong schema")
    code_revision = _require_hex40(inputs.get("code_revision"),
                                   "gate inputs")
    _validate_inputs(inputs, code_revision, repo_root)

    runs = inputs.get("runs", [])
    expect(isinstance(runs, list), "gate inputs: runs must be a list")
    run_by_preset = {}
    device_by_target = {}
    receipt_ids = set()
    for run in runs:
        preset, target, mlx = _validate_run(run, code_revision)
        expect(preset not in run_by_preset,
               "duplicate run for preset " + preset)
        device_id = run["device_id"]
        if target in device_by_target:
            expect(device_by_target[target] == device_id,
                   "conflicting device identities for " + target)
        else:
            device_by_target[target] = device_id
        run_by_preset[preset] = run
        cases = run.get("cases", {})
        expect(isinstance(cases, dict), preset + ": malformed cases")
        for case, summary in cases.items():
            expect(isinstance(summary, dict),
                   preset + ": malformed case summary " + case)
            if summary.get("status") == "PASS":
                result = summary.get("result", {})
                if case in ENGINE_CASES:
                    if result.get("terminal_count") != 1:
                        summary["status"] = "FAIL"
                        summary["reason"] = "missing terminal"
                    elif result.get("live_handles") != 0 or result.get(
                            "outstanding_leases", 0) != 0:
                        summary["status"] = "FAIL"
                        summary["reason"] = "lingering lease"
                if not _case_backend_ok(case, summary):
                    summary["status"] = "FAIL"
                    summary["reason"] = "substituted backend"
            receipt_id = summary.get("receipt_id")
            if isinstance(receipt_id, str) and receipt_id:
                expect(receipt_id not in receipt_ids,
                       "reused receipt id: " + receipt_id)
                receipt_ids.add(receipt_id)

    # Combined sanitizer evidence across the Linux target must remain separate.
    linux_sanitizers = set()
    for preset in REQUIRED_PRESETS["linux-arm64"]:
        run = run_by_preset.get(preset)
        if run is not None:
            linux_sanitizers.add(run.get("sanitizer", "none"))
    expect("asan+ubsan+tsan" not in linux_sanitizers,
           "combined sanitizer evidence is not accepted")

    replay_operations = inputs.get("replay_operations")
    expect(isinstance(replay_operations, int) and replay_operations >= 100000,
           "fewer than 100,000 eligible replay operations")

    rows = []
    # Predecessor packages: derive the decision from their technical rows.
    predecessors = inputs.get("predecessors", [])
    expect(isinstance(predecessors, list), "predecessors must be a list")
    packages = {}
    seen_predecessors = set()
    for package in predecessors:
        expect(isinstance(package, dict) and isinstance(package.get("id"), str),
               "predecessor package malformed")
        package_id = package["id"]
        expect(package_id not in seen_predecessors,
               "duplicate predecessor " + package_id)
        seen_predecessors.add(package_id)
        revision = _require_hex40(package.get("revision"),
                                  package_id + " revision")
        package_rows = package.get("rows", [])
        expect(isinstance(package_rows, list) and package_rows,
               package_id + ": missing technical rows")
        normalized_rows = []
        for row in package_rows:
            expect(isinstance(row, dict) and isinstance(row.get("id"), str),
                   package_id + ": malformed row")
            expect(row.get("status") in STATUSES,
                   package_id + ": invalid row status")
            expect(isinstance(row.get("required_for"), list),
                   package_id + ": missing required_for")
            expect(isinstance(row.get("evidence"), list),
                   package_id + ": missing evidence")
            reason = row.get("reason", "")
            expect(isinstance(reason, str), package_id + ": malformed reason")
            if row["status"] in ("N/A", "NOT_RUN"):
                expect(reason != "",
                       package_id + ": missing reason for " + row["status"])
            normalized = {
                "id": row["id"],
                "target": row.get("target", package.get("target", "portable")),
                "required_for": row["required_for"],
                "status": row["status"],
                "evidence": list(row["evidence"]),
                "reason": reason,
            }
            if row.get("optional"):
                normalized["optional"] = True
            normalized_rows.append(normalized)
        derived = _derive_package_status(normalized_rows)
        declared = package.get("status")
        expect(declared in STATUSES, package_id + ": invalid package status")
        expect(derived == declared,
               package_id + ": declared status disagrees with technical rows")
        rows.extend(normalized_rows)
        packages[package_id] = {
            "status": declared,
            "revision": revision,
            "rows": [row["id"] for row in normalized_rows],
        }
    for package_id in REQUIRED_PREDECESSORS:
        expect(package_id in seen_predecessors,
               "missing predecessor package " + package_id)

    # Optional historical rows preserved without blocking the decision.
    m1_07 = inputs.get("m1_07_optional")
    if m1_07 is not None:
        expect(isinstance(m1_07, dict) and
               m1_07.get("status") in STATUSES and
               isinstance(m1_07.get("reason"), str) and m1_07["reason"],
               "m1_07_optional: malformed optional row")
        rows.append({
            "id": "M1.07.performance",
            "target": "macos-arm64",
            "required_for": [],
            "status": m1_07["status"],
            "evidence": list(m1_07.get("evidence", [])),
            "reason": m1_07["reason"],
            "optional": True,
        })
    nightly = inputs.get("m2_05_nightly")
    if nightly is not None:
        expect(isinstance(nightly, dict) and
               nightly.get("status") in STATUSES and
               isinstance(nightly.get("reason"), str) and nightly["reason"],
               "m2_05_nightly: malformed optional row")
        rows.append({
            "id": "M2.05.nightly",
            "target": "linux-arm64",
            "required_for": [],
            "status": nightly["status"],
            "evidence": list(nightly.get("evidence", [])),
            "reason": nightly["reason"],
            "optional": True,
        })

    # Aggregate each required case per native target across its presets.
    case_rows = {}
    for target, presets in REQUIRED_PRESETS.items():
        mlx = target == "macos-arm64"
        expected_case_set = PORTABLE_CASES + (MLX_CASES if mlx else [])
        for case in expected_case_set:
            target_rows = []
            evidence = []
            reasons = []
            for preset in presets:
                run = run_by_preset.get(preset)
                if run is None:
                    target_rows.append({"status": "NOT_RUN"})
                    reasons.append((preset, "preset not run"))
                    continue
                cases = run.get("cases", {})
                summary = cases.get(case)
                status, reason = _case_row_status(
                    case, preset, run, summary, expected_case_set)
                target_rows.append({"status": status})
                if status == "PASS":
                    receipt = summary.get("receipt_id", "")
                    evidence.append(preset + ":T-M2-06." + case + ":" + receipt)
                elif reason:
                    reasons.append((preset, reason))
            status = _aggregate(target_rows)
            if status == "PASS":
                reason = ""
            elif status == "FAIL":
                reason = "; ".join(reason for _, reason in reasons
                                   if reason)
            else:
                reason = "; ".join(reason for _, reason in reasons
                                   if reason) or "required native preset missing"
            row = {
                "id": "M2.06." + case + "." + target,
                "target": target,
                "required_for": ["M2.06"],
                "status": status,
                "evidence": evidence,
                "reason": reason,
            }
            rows.append(row)
            case_rows[(target, case)] = row

    # Separate Qwen2.5 / Qwen3 and combined two-model claims.
    def model_status(case):
        row = case_rows.get(("macos-arm64", case))
        if row is None:
            return "NOT_RUN"
        return row["status"]

    qwen25_status = model_status("qwen25")
    qwen3_status = model_status("qwen3")
    if qwen25_status == "FAIL" or qwen3_status == "FAIL":
        two_model_status = "FAIL"
    elif qwen25_status == "PASS" and qwen3_status == "PASS":
        two_model_status = "PASS"
    else:
        two_model_status = "NOT_RUN"

    packages["M2.06"] = {
        "status": "PASS",  # finalized below from required rows
        "revision": code_revision,
        "rows": [row["id"] for row in rows
                 if row["id"].startswith("M2.06.")],
    }

    required_rows = [row for row in rows if not row.get("optional", False)]
    if any(row["status"] == "FAIL" for row in required_rows):
        decision = "FAIL"
    elif any(row["status"] != "PASS" for row in required_rows):
        decision = "NOT_RUN"
    else:
        decision = "PASS"
    packages["M2.06"]["status"] = decision

    # Deterministic ordering of evidence and rows.
    for row in rows:
        row["evidence"] = sorted(row["evidence"])
    rows.sort(key=lambda row: row["id"])

    return {
        "schema": 1,
        "code_revision": code_revision,
        "decision": decision,
        "two_model_status": two_model_status,
        "qwen25_status": qwen25_status,
        "qwen3_status": qwen3_status,
        "rows": rows,
        "packages": packages,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--repo-root", default=str(_REPO))
    args = parser.parse_args(argv)
    try:
        with open(args.inputs, "r", encoding="utf-8") as handle:
            inputs = json.load(handle)
        gate = build_gate(inputs, repo_root=args.repo_root)
    except (OSError, json.JSONDecodeError, ValidationError) as error:
        sys.stderr.write("m2 gate: " + str(error) + "\n")
        return 1
    text = json.dumps(gate, sort_keys=True, indent=2) + "\n"
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
