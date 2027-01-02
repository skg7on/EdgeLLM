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

"""Strict offline validator for M2.06 installed embedding qualification.

`validate_results(preset, results_dir, repo_root)` validates one native preset's
result directory: CTest inventory, executed JUnit cases, host identity, the
binary dependency closure, replay coverage, per-case structured outputs and
usage receipts. The CLI prints one deterministic JSON summary for the gate
rollup or exits nonzero on the first invalid field.
"""

import argparse
import hashlib
import json
import os
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

PORTABLE_CASES = [
    "api",
    "cycles",
    "evidence",
    "installed",
    "probe",
    "shutdown",
    "stream",
    "tiny_cli",
]
MLX_CASES = ["mlx_load", "mlx_dense", "qwen25", "qwen3"]
ENGINE_CASES = {
    "api",
    "stream",
    "shutdown",
    "cycles",
    "tiny_cli",
    "mlx_load",
    "mlx_dense",
    "qwen25",
    "qwen3",
}
EXPECTED_BACKENDS = {
    "api": "cpu_ref",
    "stream": "mock",
    "shutdown": "mock",
    "cycles": "mock",
    "evidence": None,
    "installed": "cpu_ref",
    "probe": "cpu_ref",
    "tiny_cli": "cpu_ref",
    "mlx_load": "mlx",
    "mlx_dense": "mlx",
    "qwen25": "mlx",
    "qwen3": "mlx",
}
EXPECTED_LOCKS = {
    "qwen2.5-1.5b-instruct-4bit": {
        "path": "fixtures/manifests/qwen2.5-1.5b-instruct.json",
        "kv": "fp16",
        "layers": 28,
        "from_bytes": 3670016,
        "to_bytes": 7340032,
        "prompt_ids": 34,
        "utf8_bytes": 1162,
        "mlx_dtype": "float16",
    },
    "qwen3-4b": {
        "path": "fixtures/manifests/qwen3-4b.json",
        "kv": "bf16",
        "layers": 36,
        "from_bytes": 18874368,
        "to_bytes": 37748736,
        "prompt_ids": 17,
        "utf8_bytes": 1266,
        "mlx_dtype": "bfloat16",
    },
}
SANITIZER_PATTERN = re.compile(
    r"(AddressSanitizer|LeakSanitizer|ThreadSanitizer|"
    r"UndefinedBehaviorSanitizer|runtime error:|SUMMARY: (Address|Thread|Leak)"
    r"Sanitizer)"
)
FORBIDDEN_PORTABLE_DEP = re.compile(
    r"(libmlx|/mlx|Metal|Accelerate|Python|libpython|server|libcurl|libssl|"
    r"libuv|libevent|libnghttp)"
)
SANITIZER_BY_PRESET = {
    "linux-arm64-debug": "none",
    "linux-arm64-release": "none",
    "linux-arm64-asan": "asan+ubsan",
    "linux-arm64-tsan": "tsan",
    "macos-arm64-debug": "none",
    "macos-arm64-release": "none",
}
REQUIRED_REGRESSIONS = [
    "T-M0-01.installed",
    "T-M1-06.installed",
    "T-M2-03.engine",
    "T-M2-04.load",
]


class ValidationError(Exception):
    pass


def expect(condition, message):
    if not condition:
        raise ValidationError(message)


def load_json(path):
    expect(Path(path).is_file(), "missing JSON file: " + str(path))
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError) as error:
        raise ValidationError("cannot read JSON " + str(path) + ": " + str(error))


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def preset_info(preset):
    expect(preset in SANITIZER_BY_PRESET, "unknown preset " + preset)
    if preset.startswith("linux-arm64-"):
        return {
            "target": "linux-arm64",
            "arch": "aarch64",
            "system": "Linux",
            "mlx": False,
            "sanitizer": SANITIZER_BY_PRESET[preset],
        }
    return {
        "target": "macos-arm64",
        "arch": "arm64",
        "system": "Darwin",
        "mlx": True,
        "sanitizer": SANITIZER_BY_PRESET[preset],
    }


def expected_cases(info):
    return PORTABLE_CASES + (MLX_CASES if info["mlx"] else [])


def hex40(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{40}", value) is not None


def validate_host(host, preset, info):
    expect(isinstance(host, dict), "host.json: expected an object")
    expect(host.get("schema") == 1, "host.json: wrong schema")
    expect(host.get("preset") == preset, "host.json: wrong preset")
    expect(host.get("target") == info["target"], "host.json: wrong target")
    expect(host.get("cross_build") is False,
           "cross build recorded as native qualification")
    expect(host.get("cmake_system_name") == info["system"],
           "host system does not match the preset family")
    expect(host.get("cmake_host_system_name") == info["system"],
           "CMake host system mismatch")
    expect(host.get("cmake_system_processor") == info["arch"],
           "CMake system processor mismatch")
    expect(host.get("uname_machine") == info["arch"],
           "uname machine mismatch (wrong native architecture)")
    compiler_target = host.get("compiler_target", "")
    expect(isinstance(compiler_target, str) and info["arch"] in compiler_target,
           "compiler target mismatch: " + str(compiler_target))
    expect("x86_64" not in compiler_target,
           "x86_64 compiler target cannot qualify an ARM64 row")
    expect(host.get("mlx_enabled") is info["mlx"],
           "MLX enablement does not match the preset target")
    sanitizer = host.get("sanitizer")
    expect(isinstance(sanitizer, str) and sanitizer != "",
           "missing sanitizer identity")
    expect(not (("asan" in sanitizer) and ("tsan" in sanitizer)),
           "combined sanitizer evidence is not accepted")
    expect(sanitizer == info["sanitizer"],
           "sanitizer identity " + sanitizer + " does not match " + preset)
    tested = host.get("tested_commit")
    revision = host.get("code_revision")
    expect(hex40(tested) and hex40(revision),
           "missing or malformed tested commit")
    expect(tested == revision,
           "tested commit does not match the code revision (wrong head)")
    expect(isinstance(host.get("device_id"), str) and host["device_id"],
           "missing device identity")
    if info["mlx"]:
        serial = host.get("serial_cases", [])
        expect(isinstance(serial, list) and "qwen25" in serial and
               "qwen3" in serial,
               "real checkpoint tests are not recorded as serialized")
    return sanitizer


def parse_junit(path):
    expect(Path(path).is_file(), "missing JUnit file: " + str(path))
    try:
        tree = ET.parse(path)
    except ET.ParseError as error:
        raise ValidationError("malformed JUnit " + str(path) + ": " + str(error))
    statuses = {}
    text_parts = []
    for testcase in tree.getroot().iter("testcase"):
        name = testcase.get("name", "")
        if not name:
            continue
        expect(name not in statuses, "duplicate JUnit case " + name)
        if testcase.find("failure") is not None or testcase.find("error") is not None:
            statuses[name] = "failed"
        elif testcase.find("skipped") is not None:
            statuses[name] = "skipped"
        else:
            statuses[name] = "passed"
        text_parts.append(ET.tostring(testcase, encoding="unicode"))
    return statuses, "\n".join(text_parts)


def parse_inventory(path):
    document = load_json(path)
    expect(isinstance(document, dict) and isinstance(document.get("tests"), list),
           "inventory.json: expected a ctest JSON test list")
    names = []
    for entry in document["tests"]:
        expect(isinstance(entry, dict) and isinstance(entry.get("name"), str),
               "inventory.json: malformed test entry")
        names.append(entry["name"])
    return names


def validate_closure(results_dir, info, host, sanitizer):
    closure = load_json(results_dir / "closure.json")
    expect(isinstance(closure, dict) and closure.get("schema") == 1,
           "closure.json: wrong schema")
    expect(closure.get("target") == info["target"],
           "closure.json: target mismatch")
    expect(closure.get("mlx_enabled") is info["mlx"],
           "closure.json: MLX flag mismatch")
    binaries = closure.get("binaries")
    expect(isinstance(binaries, list), "closure.json: missing binaries")
    by_name = {}
    for binary in binaries:
        expect(isinstance(binary, dict) and isinstance(binary.get("name"), str),
               "closure.json: malformed binary row")
        expect(binary["name"] not in by_name,
               "closure.json: duplicate binary " + binary["name"])
        by_name[binary["name"]] = binary
    for required in ("consumer", "example", "edgellm"):
        expect(required in by_name,
               "dependency closure missing " + required)
    allowlist = closure.get("allowlist")
    expect(isinstance(allowlist, list) and allowlist,
           "closure.json: missing explicit dependency allowlist")
    allowed = set(allowlist)
    if sanitizer == "asan+ubsan":
        allowed.update({"libasan.so", "libubsan.so"})
    elif sanitizer == "tsan":
        allowed.add("libtsan.so")
    san_regex = re.compile(r"lib(asan|ubsan|tsan)")
    for name, binary in by_name.items():
        expect(isinstance(binary.get("architecture"), str) and
               binary["architecture"] == info["arch"],
               "closure: " + name + " wrong architecture")
        expect(isinstance(binary.get("exit_status"), int),
               "closure: " + name + " missing external exit status")
        if name == "consumer":
            expect(binary["exit_status"] == 0,
                   "closure: external consumer failed")
        needed = binary.get("needed", [])
        rpaths = binary.get("rpath", [])
        undefined = binary.get("undefined_symbols", [])
        expect(isinstance(needed, list) and isinstance(rpaths, list) and
               isinstance(undefined, list),
               "closure: malformed linkage fields for " + name)
        portable = binary.get("kind") == "portable" or name in ("consumer", "example")
        if portable:
            expect(not rpaths,
                   "portable binary " + name + " has an RPATH")
        for entry in rpaths:
            expect(not re.search(r"(^/|build/|src/|" + re.escape(str(info["target"])) + r")", entry)
                   or entry.startswith("@loader_path") or entry.startswith("$ORIGIN"),
                   "closure: " + name + " has a source/build RPATH: " + entry)
        for entry in needed + undefined:
            text = str(entry)
            if portable or not info["mlx"]:
                expect(FORBIDDEN_PORTABLE_DEP.search(text) is None,
                       "closure: " + name + " has forbidden dependency " + text)
            if san_regex.search(text):
                expect(sanitizer != "none",
                       "closure: sanitizer runtime in a non-sanitizer preset")
        for entry in needed:
            base = os.path.basename(str(entry))
            expect(base in allowed,
                   "closure: " + name + " dependency not allowlisted: " + base)
        for entry in undefined:
            if "Python" in str(entry) or "_Py" in str(entry):
                raise ValidationError(
                    "closure: " + name + " has an undefined Python symbol")
    return True


def validate_replay(results_dir):
    replay = load_json(results_dir / "replay.json")
    expect(isinstance(replay, dict), "replay.json: expected an object")
    qualification = replay.get("qualification", {})
    if isinstance(qualification, dict):
        operations = qualification.get("distinct_actions_per_run")
        qualifies = qualification.get("qualifies")
        expect(qualifies is True,
               "replay.json: M2.05 qualification does not qualify")
    else:
        operations = replay.get("eligible_replay_operations")
    if operations is None:
        operations = replay.get("distinct_actions")
    expect(isinstance(operations, int) and operations >= 100000,
           "replay.json: fewer than 100,000 eligible replay operations")
    return operations


def validate_case_result(case, result, info, host, repo_root):
    expect(isinstance(result, dict), case + ": result.json expected an object")
    expect(result.get("schema") == 1, case + ": wrong schema")
    expect(result.get("case") == "T-M2-06." + case, case + ": wrong case name")
    expect(result.get("ok") is True, case + ": ok is not true")
    expect(result.get("check_failures") == 0,
           case + ": check failures present")
    expect(result.get("preset") == host["preset"],
           case + ": preset mismatch")
    expect(result.get("target") == info["target"],
           case + ": target mismatch")
    expect(result.get("tested_commit") == host["tested_commit"],
           case + ": tested commit mismatch (wrong head)")
    expect(isinstance(result.get("receipt_id"), str) and result["receipt_id"],
           case + ": missing receipt id")
    expect(result.get("terminal_count") == 1,
           case + ": missing or duplicate terminal")
    expect(result.get("terminal_reason") in {
        "max_tokens", "eos", "stop", "cancelled", "deadline", "failed"},
        case + ": missing terminal reason")
    expect(result.get("live_handles") == 0,
           case + ": lingering live backend handles")
    expect(result.get("outstanding_leases") == 0,
           case + ": lingering outstanding leases")
    expected_backend = EXPECTED_BACKENDS[case]
    if expected_backend is not None:
        expect(result.get("backend") == expected_backend,
               case + ": substituted backend " + str(result.get("backend")))

    if case == "api":
        expect(result.get("tokens") == [153, 237], "api: transcript drift")
        expect(result.get("positions") == [3, 4], "api: position drift")
    elif case == "stream":
        expect(result.get("forward_calls") == 5 and result.get("emitted") == 5,
               "stream: forward/emitted count")
        expect(result.get("terminal_reason") == "stop",
               "stream: terminal reason")
        expect(result.get("positions_unique") is True,
               "stream: positions not unique")
        expect(result.get("dispatches_while_unacknowledged") == 0,
               "stream: unacknowledged dispatch observed")
        expect(result.get("duplicate_ack") is False and
               result.get("stale_ack") is False,
               "stream: invalid acknowledgment accepted")
        expect(result.get("post_terminal_token") == 0,
               "stream: token after terminal")
    elif case == "shutdown":
        expect(result.get("timeout_count") == 2,
               "shutdown: missing timeout evidence")
        expect(result.get("identities_retained") is True,
               "shutdown: live identities not retained")
        expect(result.get("red_control_detected") is True,
               "shutdown: early-release control not detected")
    elif case == "cycles":
        expect(result.get("attempted") == 100 and result.get("completed") == 100,
               "cycles: incomplete 100-cycle qualification")
        expect(result.get("failures") == 0, "cycles: recorded failures")
        expect(result.get("baseline_bytes", 0) > 0,
               "cycles: missing host baseline")
        expect(result.get("device_cycles") == 0,
               "cycles: real device cycles mixed into the mock lifetime row")
    elif case == "evidence":
        expect(result.get("mutations_checked", 0) >= 24,
               "evidence: too few checker mutations")
    elif case == "installed":
        expect(result.get("consumer_exit") == 0,
               "installed: external consumer failed")
        expect(result.get("relocated") is True,
               "installed: relocation not proven")
        expect(result.get("negative_control_missing_config") is True,
               "installed: missing-config negative control absent")
        expect(result.get("portable_metadata_clean") is True,
               "installed: portable metadata not clean")
        expect(result.get("tokens") == [153, 237],
               "installed: consumer transcript drift")
    elif case == "probe":
        builtins = result.get("builtins", [])
        expect(isinstance(builtins, list) and "mock" in builtins and
               "cpu_ref" in builtins, "probe: missing portable builtins")
        if info["mlx"]:
            expect("mlx" in builtins, "probe: missing mlx builtin")
            expect(result.get("mlx_device_ceiling") == 16384,
                   "probe: missing device envelope row")
        else:
            expect("mlx" not in builtins,
                   "probe: mlx present on a portable build")
        expect(result.get("model_context") == 64 and
               result.get("transaction_available") is True,
               "probe: tiny model negotiation drift")
        expect(result.get("transaction_device_only") is False,
               "probe: device-only probe fabricated model context")
    elif case == "tiny_cli":
        expect(result.get("tokens") == [153, 237],
               "tiny_cli: token transcript drift")
        expect(result.get("text_byte") == "D", "tiny_cli: text byte drift")
        expect(result.get("receipt_present") is True,
               "tiny_cli: missing engine receipt")
        expect(result.get("receipt_absent_without_env") is True,
               "tiny_cli: receipt not opt-in")
        expect(result.get("zero_forwards") is True,
               "tiny_cli: zero-output forward count")
    elif case == "mlx_load":
        models = result.get("models", [])
        expect(isinstance(models, list) and models,
               "mlx_load: missing verified model rows")
        seen = set()
        for model in models:
            lock = model.get("lock")
            expect(lock in EXPECTED_LOCKS,
                   "mlx_load: unknown lock " + str(lock))
            seen.add(lock)
            spec = EXPECTED_LOCKS[lock]
            lock_path = Path(repo_root) / spec["path"]
            expect(model.get("lock_sha256") == sha256_file(lock_path),
                   "mlx_load: stale lock digest for " + lock)
            expect(model.get("kv") == spec["kv"],
                   "mlx_load: wrong KV precision for " + lock)
            expect(model.get("max_context") == 2048 and
                   model.get("max_context") != 16384,
                   "mlx_load: device ceiling became a model context claim")
            expect(model.get("transaction_available") is False,
                   "mlx_load: Qwen transaction enabled before Task 6")
            expect(model.get("quote_resident", 0) > 0,
                   "mlx_load: missing load quote")
            expect(model.get("root_unchanged") is True,
                   "mlx_load: model root changed")
            expect(model.get("failed_identity_clean") is True and
                   model.get("fresh_load") is True,
                   "mlx_load: cleanup or fresh load not proven")
        if info["mlx"]:
            expect(seen, "mlx_load: no model verified")
    elif case == "mlx_dense":
        models = result.get("models", [])
        expect(isinstance(models, list) and models,
               "mlx_dense: missing verified model rows")
        for model in models:
            lock = model.get("lock")
            expect(lock in EXPECTED_LOCKS,
                   "mlx_dense: unknown lock " + str(lock))
            spec = EXPECTED_LOCKS[lock]
            lock_path = Path(repo_root) / spec["path"]
            expect(model.get("lock_sha256") == sha256_file(lock_path),
                   "mlx_dense: stale lock digest for " + lock)
            expect(model.get("kv") == spec["kv"],
                   "mlx_dense: wrong KV precision for " + lock)
            expect(model.get("fenced_layers") == spec["layers"] and
                   model.get("expected_layers") == spec["layers"],
                   "mlx_dense: fenced layer count mismatch")
            expect(model.get("dtype_mismatches") == 0,
                   "mlx_dense: KV dtype mismatch")
            expect(model.get("k_dtype_counts", {}).get(spec["mlx_dtype"]) ==
                   spec["layers"] and
                   model.get("v_dtype_counts", {}).get(spec["mlx_dtype"]) ==
                   spec["layers"],
                   "mlx_dense: observed KV dtype counts")
            expect(model.get("budget_boundary_ok") is True and
                   model.get("cancel_after_prefill") is True and
                   model.get("cancel_during_decode") is True,
                   "mlx_dense: budget/cancel qualification missing")
            growth = model.get("growth", {})
            expect(growth.get("from_slots") == 128 and
                   growth.get("to_slots") == 256,
                   "mlx_dense: growth slot proof missing")
            expect(growth.get("from_bytes") == spec["from_bytes"] and
                   growth.get("to_bytes") == spec["to_bytes"],
                   "mlx_dense: growth byte proof mismatch")
    elif case in ("qwen25", "qwen3"):
        lock = "qwen2.5-1.5b-instruct-4bit" if case == "qwen25" else "qwen3-4b"
        spec = EXPECTED_LOCKS[lock]
        lock_path = Path(repo_root) / spec["path"]
        expect(result.get("lock") == lock, case + ": wrong lock")
        expect(result.get("lock_sha256") == sha256_file(lock_path),
               case + ": stale lock digest")
        expect(result.get("kv") == spec["kv"], case + ": wrong KV precision")
        expect(result.get("prompt_ids_count") == spec["prompt_ids"],
               case + ": prompt id count drift")
        expect(result.get("generated_ids_count") == 256,
               case + ": generated id count drift")
        expect(result.get("utf8_bytes") == spec["utf8_bytes"],
               case + ": UTF-8 byte count drift")
        expect(result.get("terminal_reason") == "max_tokens",
               case + ": terminal reason drift")
        expect(result.get("engine_backend") == "mlx",
               case + ": engine did not run on MLX")
        expect(result.get("layers") == spec["layers"],
               case + ": layer count")
        expect(result.get("fenced_layers") == spec["layers"],
               case + ": fenced layer count")
        for dtype_key in ("k_dtype_counts", "v_dtype_counts"):
            counts = result.get(dtype_key, {})
            expect(counts == {spec["mlx_dtype"]: spec["layers"]},
                   case + ": observed KV dtype counts")
        expect(result.get("fenced_epochs", 0) > 0 and
               result.get("committed_epochs", 0) > 0,
               case + ": missing fence/commit counters")
        for digest_key in ("prompt_digest", "generated_digest"):
            value = result.get(digest_key, "")
            expect(isinstance(value, str) and
                   re.fullmatch(r"[0-9a-f]{64}", value) is not None,
                   case + ": malformed " + digest_key)
        expect(result.get("oracle_match") is True and
               result.get("m1_control_match") is True,
               case + ": oracle/M1 control mismatch")
        expect(result.get("serial_isolated") is True,
               case + ": checkpoint test not serialized for peak isolation")
    return True


def validate_results(preset, results_dir, repo_root):
    info = preset_info(preset)
    results_dir = Path(results_dir)
    expect(results_dir.is_dir(), "results directory missing: " + str(results_dir))
    host = load_json(results_dir / "host.json")
    sanitizer = validate_host(host, preset, info)
    validate_closure(results_dir, info, host, sanitizer)
    replay_operations = validate_replay(results_dir)

    expected = expected_cases(info)
    inventory_names = parse_inventory(results_dir / "inventory.json")
    m206_names = [name for name in inventory_names if name.startswith("T-M2-06.")]
    expect(len(m206_names) == len(set(m206_names)),
           "inventory: duplicate T-M2-06 suffix")
    expected_names = ["T-M2-06." + case for case in expected]
    observed_suffixes = [name[len("T-M2-06."):] for name in m206_names]
    expect(sorted(observed_suffixes) == sorted(expected),
           "inventory: suffix set mismatch: " + str(sorted(observed_suffixes)))
    if not info["mlx"]:
        for case in MLX_CASES:
            expect(case not in observed_suffixes,
                   "inventory: MLX case on Linux preset: " + case)

    statuses, junit_text = parse_junit(results_dir / "m206.xml")
    expect(set(statuses.keys()) == set(expected_names),
           "JUnit: executed case set differs from inventory")
    for name in expected_names:
        expect(statuses[name] == "passed",
               "JUnit: required case did not pass: " + name +
               " (" + statuses[name] + ")")
    expect(SANITIZER_PATTERN.search(junit_text) is None,
           "sanitizer diagnostic present in M2.06 JUnit output")

    regression_statuses, regression_text = parse_junit(
        results_dir / "regressions.xml")
    for name in REQUIRED_REGRESSIONS:
        expect(regression_statuses.get(name) == "passed",
               "regressions: predecessor case not passed: " + name)
    expect(SANITIZER_PATTERN.search(regression_text) is None,
           "sanitizer diagnostic present in regression JUnit output")

    receipt_ids = set()
    cases_summary = {}
    for case in expected:
        result_path = results_dir / case / "result.json"
        result = load_json(result_path)
        validate_case_result(case, result, info, host, repo_root)
        text = json.dumps(result, sort_keys=True)
        for log_key in ("stdout", "stderr", "log"):
            if isinstance(result.get(log_key), str):
                text += "\n" + result[log_key]
        expect(SANITIZER_PATTERN.search(text) is None,
               "sanitizer diagnostic present in " + case + " result")
        receipt_id = result["receipt_id"]
        expect(receipt_id not in receipt_ids,
               "reused receipt id: " + receipt_id)
        receipt_ids.add(receipt_id)
        cases_summary[case] = {
            "status": "PASS",
            "backend": result["backend"],
            "receipt_id": receipt_id,
            "terminal_count": result["terminal_count"],
            "live_handles": result["live_handles"],
            "result": result,
        }

    return {
        "schema": 1,
        "preset": preset,
        "target": info["target"],
        "mlx_enabled": info["mlx"],
        "sanitizer": sanitizer,
        "tested_commit": host["tested_commit"],
        "code_revision": host["code_revision"],
        "device_id": host["device_id"],
        "closure_ok": True,
        "replay_operations": replay_operations,
        "status": "PASS",
        "cases": cases_summary,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", required=True)
    parser.add_argument("--results", required=True)
    parser.add_argument("--repo-root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--summary-out", default="")
    args = parser.parse_args(argv)
    try:
        summary = validate_results(args.preset, args.results, args.repo_root)
    except ValidationError as error:
        sys.stderr.write("check-m206: " + str(error) + "\n")
        return 1
    text = json.dumps(summary, sort_keys=True, indent=2) + "\n"
    if args.summary_out:
        Path(args.summary_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.summary_out).write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
