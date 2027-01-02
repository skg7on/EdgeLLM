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

"""T-M2-06.evidence: negative controls for ci/check-m206.py and tools/gates/m2.py.

Builds one valid synthetic result directory for every native preset and one
valid synthetic gate-input manifest, verifies the clean pass, then mutates one
field at a time and requires each corruption to be rejected for its intended
reason. The gate rollup controls assert the Qwen2.5/Qwen3 combination rules.
"""

import argparse
import copy
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CHECK = load_module("check_m206", REPO_ROOT / "ci" / "check-m206.py")
GATE = load_module("m2_gate", REPO_ROOT / "tools" / "gates" / "m2.py")

CODE_REVISION = "a" * 40
LINUX_PRESETS = {
    "linux-arm64-debug": "none",
    "linux-arm64-release": "none",
    "linux-arm64-asan": "asan+ubsan",
    "linux-arm64-tsan": "tsan",
}
MAC_PRESETS = {"macos-arm64-debug": "none", "macos-arm64-release": "none"}


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def lock_digest(lock_key):
    return sha256_file(REPO_ROOT / CHECK.EXPECTED_LOCKS[lock_key]["path"])


def make_case_result(case, preset, target, mlx, receipt_suffix):
    backend = CHECK.EXPECTED_BACKENDS.get(case) or "cpu_ref"
    result = {
        "schema": 1,
        "case": "T-M2-06." + case,
        "ok": True,
        "check_failures": 0,
        "preset": preset,
        "target": target,
        "tested_commit": CODE_REVISION,
        "receipt_id": preset + ":" + case + ":" + receipt_suffix,
        "terminal_count": 1,
        "terminal_reason": "max_tokens",
        "live_handles": 0,
        "outstanding_leases": 0,
        "backend": backend,
    }
    if case == "api":
        result.update({"tokens": [153, 237], "positions": [3, 4]})
    elif case == "stream":
        result.update({
            "backend": "mock",
            "forward_calls": 5,
            "emitted": 5,
            "terminal_reason": "stop",
            "positions_unique": True,
            "dispatches_while_unacknowledged": 0,
            "duplicate_ack": False,
            "stale_ack": False,
            "post_terminal_token": 0,
        })
    elif case == "shutdown":
        result.update({
            "backend": "mock",
            "timeout_count": 2,
            "identities_retained": True,
            "red_control_detected": True,
        })
    elif case == "cycles":
        result.update({
            "backend": "mock",
            "attempted": 100,
            "completed": 100,
            "failures": 0,
            "baseline_bytes": 156712,
            "device_cycles": 0,
        })
    elif case == "evidence":
        result.update({"mutations_checked": 30})
    elif case == "installed":
        result.update({
            "consumer_exit": 0,
            "relocated": True,
            "negative_control_missing_config": True,
            "portable_metadata_clean": True,
            "tokens": [153, 237],
        })
    elif case == "probe":
        builtins = ["mock", "cpu_ref"] + (["mlx"] if mlx else [])
        result.update({
            "builtins": builtins,
            "mlx_device_ceiling": 16384,
            "model_context": 64,
            "transaction_available": True,
            "transaction_device_only": False,
        })
    elif case == "tiny_cli":
        result.update({
            "tokens": [153, 237],
            "text_byte": "D",
            "receipt_present": True,
            "receipt_absent_without_env": True,
            "zero_forwards": True,
            "lock": "tiny-gqa",
        })
    elif case == "mlx_load":
        models = []
        for lock_key, spec in CHECK.EXPECTED_LOCKS.items():
            models.append({
                "lock": lock_key,
                "lock_sha256": lock_digest(lock_key),
                "kv": spec["kv"],
                "max_context": 2048,
                "transaction_available": False,
                "quote_resident": 123456,
                "root_unchanged": True,
                "failed_identity_clean": True,
                "fresh_load": True,
            })
        result["models"] = models
    elif case == "mlx_dense":
        models = []
        for lock_key, spec in CHECK.EXPECTED_LOCKS.items():
            models.append({
                "lock": lock_key,
                "lock_sha256": lock_digest(lock_key),
                "kv": spec["kv"],
                "fenced_layers": spec["layers"],
                "expected_layers": spec["layers"],
                "dtype_mismatches": 0,
                "k_dtype_counts": {spec["mlx_dtype"]: spec["layers"]},
                "v_dtype_counts": {spec["mlx_dtype"]: spec["layers"]},
                "budget_boundary_ok": True,
                "cancel_after_prefill": True,
                "cancel_during_decode": True,
                "growth": {
                    "from_slots": 128,
                    "to_slots": 256,
                    "from_bytes": spec["from_bytes"],
                    "to_bytes": spec["to_bytes"],
                },
            })
        result["models"] = models
    elif case in ("qwen25", "qwen3"):
        lock_key = ("qwen2.5-1.5b-instruct-4bit" if case == "qwen25"
                    else "qwen3-4b")
        spec = CHECK.EXPECTED_LOCKS[lock_key]
        result.update({
            "lock": lock_key,
            "lock_sha256": lock_digest(lock_key),
            "kv": spec["kv"],
            "prompt_ids_count": spec["prompt_ids"],
            "generated_ids_count": 256,
            "utf8_bytes": spec["utf8_bytes"],
            "terminal_reason": "max_tokens",
            "engine_backend": "mlx",
            "layers": spec["layers"],
            "fenced_layers": spec["layers"],
            "k_dtype_counts": {spec["mlx_dtype"]: spec["layers"]},
            "v_dtype_counts": {spec["mlx_dtype"]: spec["layers"]},
            "fenced_epochs": 256,
            "committed_epochs": 256,
            "prompt_digest": "b" * 64,
            "generated_digest": "c" * 64,
            "oracle_match": True,
            "m1_control_match": True,
            "serial_isolated": True,
        })
    return result


def write_results(directory, preset, sanitizer, device_id):
    directory = Path(directory)
    linux = preset.startswith("linux-arm64-")
    target = "linux-arm64" if linux else "macos-arm64"
    mlx = not linux
    machine = "aarch64" if linux else "arm64"
    system = "Linux" if linux else "Darwin"
    compiler = ("aarch64-unknown-linux-gnu" if linux
                else "arm64-apple-macos26.0")
    cases = CHECK.PORTABLE_CASES + (CHECK.MLX_CASES if mlx else [])
    directory.mkdir(parents=True, exist_ok=True)
    host = {
        "schema": 1,
        "preset": preset,
        "target": target,
        "uname_machine": machine,
        "cmake_system_name": system,
        "cmake_host_system_name": system,
        "cmake_system_processor": machine,
        "compiler_target": compiler,
        "cross_build": False,
        "mlx_enabled": mlx,
        "sanitizer": sanitizer,
        "tested_commit": CODE_REVISION,
        "code_revision": CODE_REVISION,
        "device_id": device_id,
    }
    if mlx:
        host["serial_cases"] = ["qwen25", "qwen3"]
    (directory / "host.json").write_text(json.dumps(host), encoding="utf-8")
    (directory / "inventory.json").write_text(json.dumps({
        "tests": [{"name": "T-M2-06." + case} for case in cases]
    }), encoding="utf-8")
    testcases = "\n".join(
        f'    <testcase name="T-M2-06.{case}"/>' for case in cases)
    (directory / "m206.xml").write_text(
        '<testsuite name="m206">\n' + testcases + "\n</testsuite>\n",
        encoding="utf-8")
    regression_cases = "\n".join(
        f'    <testcase name="{name}"/>' for name in CHECK.REQUIRED_REGRESSIONS)
    (directory / "regressions.xml").write_text(
        '<testsuite name="regressions">\n' + regression_cases +
        "\n</testsuite>\n", encoding="utf-8")
    needed = ["libc.so.6"] if linux else ["libSystem.B.dylib"]
    allowlist = ["libc.so.6", "libSystem.B.dylib"]
    if linux and sanitizer == "asan+ubsan":
        needed += ["libasan.so", "libubsan.so"]
    elif linux and sanitizer == "tsan":
        needed += ["libtsan.so"]
    if mlx:
        allowlist.append("libmlx.dylib")
    binaries = []
    for name, kind in (("consumer", "portable"), ("example", "portable"),
                       ("edgellm", "cli")):
        binary_needed = list(needed)
        if mlx and kind == "cli":
            binary_needed.append("@rpath/libmlx.dylib")
        binaries.append({
            "name": name,
            "kind": kind,
            "architecture": machine,
            "exit_status": 0,
            "rpath": [],
            "needed": binary_needed,
            "undefined_symbols": [],
        })
    (directory / "closure.json").write_text(json.dumps({
        "schema": 1,
        "target": target,
        "mlx_enabled": mlx,
        "binaries": binaries,
        "allowlist": allowlist,
    }), encoding="utf-8")
    (directory / "replay.json").write_text(json.dumps({
        "qualification": {
            "distinct_actions_per_run": 100000,
            "qualifies": True,
        }
    }), encoding="utf-8")
    for case in cases:
        case_dir = directory / case
        case_dir.mkdir(parents=True, exist_ok=True)
        result = make_case_result(case, preset, target, mlx, device_id)
        (case_dir / "result.json").write_text(
            json.dumps(result, sort_keys=True, indent=2) + "\n",
            encoding="utf-8")


def build_valid_tree(root):
    root = Path(root)
    results = {}
    for preset, sanitizer in {**LINUX_PRESETS, **MAC_PRESETS}.items():
        directory = root / "results" / preset
        device_id = ("linux-agent-1" if preset.startswith("linux")
                     else "mac-agent-1")
        write_results(directory, preset, sanitizer, device_id)
        results[preset] = CHECK.validate_results(preset, directory, REPO_ROOT)
    return results


def build_gate_inputs(root, results, presets=None):
    root = Path(root)
    presets = list(results.keys()) if presets is None else presets
    inputs_dir = root / "gate-repo" / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    records = []
    runs = []
    for preset in presets:
        summary = copy.deepcopy(results[preset])
        rel = "inputs/" + preset + ".json"
        path = root / "gate-repo" / rel
        path.write_text(json.dumps(summary, sort_keys=True) + "\n",
                        encoding="utf-8")
        records.append({
            "path": rel,
            "sha256": sha256_file(path),
            "tested_sha": CODE_REVISION,
            "target": summary["target"],
            "command": "ctest --preset " + preset + " -R '^T-M2-06[.]'",
            "status": "PASS",
        })
        runs.append(summary)
    predecessors = []
    for index, package_id in enumerate(
            ["M2.01", "M2.02", "M2.03", "M2.04", "M2.05"]):
        predecessors.append({
            "id": package_id,
            "revision": format(index + 1, "040x"),
            "target": "linux-arm64",
            "status": "PASS",
            "rows": [{
                "id": package_id + ".technical",
                "target": "linux-arm64",
                "required_for": ["M2"],
                "status": "PASS",
                "evidence": ["artifacts/M2/" + package_id + "/gate.json"],
                "reason": "",
            }],
        })
    return {
        "schema": 1,
        "code_revision": CODE_REVISION,
        "inputs": records,
        "runs": runs,
        "predecessors": predecessors,
        "replay_operations": 100000,
        "m1_07_optional": {
            "status": "FAIL",
            "reason": "prefill/decode 0.800/0.645 below 0.90 preserved for M5",
            "evidence": ["artifacts/M1/M1.07/README.md"],
        },
        "m2_05_nightly": {
            "status": "NOT_RUN",
            "reason": "nightly history pending",
            "evidence": ["artifacts/M2/M2.05/gate.json"],
        },
    }


def mutated_result(directory, preset, case, mutate):
    directory = Path(directory)
    path = directory / case / "result.json"
    result = json.loads(path.read_text(encoding="utf-8"))
    mutate(result)
    path.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n",
                    encoding="utf-8")


class M206EvidenceTest(unittest.TestCase):
    def setUp(self):
        self.temp = Path(tempfile.mkdtemp(prefix="edgellm-m206-"))
        self.results = build_valid_tree(self.temp)

    def tearDown(self):
        shutil.rmtree(self.temp, ignore_errors=True)

    def check_rejects(self, preset, mutation):
        directory = self.temp / "results" / preset
        backup = self.temp / ("backup-" + preset)
        if backup.exists():
            shutil.rmtree(backup)
        shutil.copytree(directory, backup)
        try:
            mutation(directory)
            with self.assertRaises(CHECK.ValidationError):
                CHECK.validate_results(preset, directory, REPO_ROOT)
        finally:
            shutil.rmtree(directory)
            shutil.copytree(backup, directory)

    def test_valid_results(self):
        for preset in self.results:
            directory = self.temp / "results" / preset
            summary = CHECK.validate_results(preset, directory, REPO_ROOT)
            self.assertEqual(summary["status"], "PASS")
            self.assertEqual(summary["target"], self.results[preset]["target"])

    def test_checker_negative_controls(self):
        linux = "linux-arm64-debug"
        mac = "macos-arm64-debug"
        asan = "linux-arm64-asan"

        def edit_json(preset, rel, mutate):
            path = self.temp / "results" / preset / rel
            document = json.loads(path.read_text(encoding="utf-8"))
            mutate(document)
            path.write_text(json.dumps(document), encoding="utf-8")

        self.check_rejects(linux, lambda d: edit_json(
            linux, "host.json", lambda h: h.update(uname_machine="x86_64")))
        self.check_rejects(linux, lambda d: edit_json(
            linux, "host.json", lambda h: h.update(cross_build=True)))
        self.check_rejects(linux, lambda d: edit_json(
            linux, "host.json", lambda h: h.update(
                cmake_system_name="Darwin", uname_machine="arm64")))
        self.check_rejects(mac, lambda d: edit_json(
            mac, "host.json", lambda h: h.update(mlx_enabled=False)))
        self.check_rejects(linux, lambda d: edit_json(
            linux, "inventory.json",
            lambda doc: doc["tests"].append({"name": "T-M2-06.api"})))
        self.check_rejects(linux, lambda d: edit_json(
            linux, "inventory.json",
            lambda doc: doc["tests"].pop()))
        self.check_rejects(linux, lambda d: (d / "m206.xml").write_text(
            (d / "m206.xml").read_text(encoding="utf-8").replace(
                '<testcase name="T-M2-06.api"/>',
                '<testcase name="T-M2-06.api"><skipped/></testcase>'),
            encoding="utf-8"))
        self.check_rejects(linux, lambda d: edit_json(
            linux, "host.json",
            lambda h: h.update(tested_commit="b" * 40)))
        self.check_rejects(mac, lambda d: mutated_result(
            d, mac, "qwen25", lambda r: r.update(lock_sha256="0" * 64)))
        self.check_rejects(linux, lambda d: mutated_result(
            d, linux, "api", lambda r: r.update(
                receipt_id="linux-arm64-debug:stream:linux-agent-1")))
        self.check_rejects(mac, lambda d: mutated_result(
            d, mac, "qwen3", lambda r: r.update(
                receipt_id="macos-arm64-debug:qwen25:mac-agent-1")))
        self.check_rejects(linux, lambda d: mutated_result(
            d, linux, "api", lambda r: r.update(terminal_count=0)))
        self.check_rejects(linux, lambda d: mutated_result(
            d, linux, "shutdown", lambda r: r.update(live_handles=1)))
        self.check_rejects(linux, lambda d: mutated_result(
            d, linux, "cycles", lambda r: r.update(completed=99)))
        self.check_rejects(linux, lambda d: (d / "closure.json").unlink())
        self.check_rejects(linux, lambda d: edit_json(
            linux, "closure.json",
            lambda c: c["binaries"][0].update(needed=["libpython3.14.so"])))
        self.check_rejects(linux, lambda d: edit_json(
            linux, "closure.json",
            lambda c: c["binaries"][1].update(rpath=["/repo/build/lib"])))
        self.check_rejects(linux, lambda d: edit_json(
            linux, "replay.json",
            lambda r: r["qualification"].update(
                distinct_actions_per_run=99999)))
        self.check_rejects(asan, lambda d: edit_json(
            asan, "host.json",
            lambda h: h.update(sanitizer="asan+ubsan+tsan")))
        self.check_rejects(linux, lambda d: mutated_result(
            d, linux, "tiny_cli", lambda r: r.update(backend="mock")))
        self.check_rejects(mac, lambda d: mutated_result(
            d, mac, "qwen3", lambda r: r.update(utf8_bytes=1265)))
        self.check_rejects(mac, lambda d: mutated_result(
            d, mac, "mlx_load", lambda r: r["models"][0].update(
                max_context=16384)))
        self.check_rejects(mac, lambda d: mutated_result(
            d, mac, "mlx_dense", lambda r: r["models"][1].update(
                growth={"from_slots": 128, "to_slots": 256,
                        "from_bytes": 18874368, "to_bytes": 18874368})))
        self.check_rejects(linux, lambda d: mutated_result(
            d, linux, "api", lambda r: r.update(
                stderr="==1==ERROR: AddressSanitizer: heap-use-after-free")))

    def test_gate_controls(self):
        inputs = build_gate_inputs(self.temp, self.results)
        valid = GATE.build_gate(inputs, repo_root=self.temp / "gate-repo")
        self.assertEqual(valid["decision"], "PASS")
        self.assertEqual(valid["two_model_status"], "PASS")
        self.assertEqual(valid["qwen25_status"], "PASS")
        self.assertEqual(valid["qwen3_status"], "PASS")

        # Missing Apple hardware: two-model claim stays NOT_RUN, never PASS.
        missing_inputs = copy.deepcopy(inputs)
        missing_inputs["runs"] = [
            run for run in missing_inputs["runs"]
            if run["target"] != "macos-arm64"
        ]
        missing_inputs["inputs"] = [
            entry for entry in missing_inputs["inputs"]
            if entry["target"] != "macos-arm64"
        ]
        missing_mac = GATE.build_gate(missing_inputs,
                                      repo_root=self.temp / "gate-repo")
        self.assertEqual(missing_mac["two_model_status"], "NOT_RUN")
        self.assertNotEqual(missing_mac["decision"], "PASS")

        # Qwen3 failure blocks Qwen3 and the combined claim, not Qwen2.5.
        wrong_inputs = copy.deepcopy(inputs)
        for run in wrong_inputs["runs"]:
            if run["target"] == "macos-arm64":
                run["cases"]["qwen3"]["status"] = "FAIL"
        wrong_qwen3 = GATE.build_gate(wrong_inputs,
                                      repo_root=self.temp / "gate-repo")
        self.assertEqual(wrong_qwen3["two_model_status"], "FAIL")
        self.assertEqual(wrong_qwen3["qwen3_status"], "FAIL")
        self.assertEqual(wrong_qwen3["qwen25_status"], "PASS")

        # A skipped Linux required case cannot qualify.
        skipped_inputs = copy.deepcopy(inputs)
        for run in skipped_inputs["runs"]:
            if run["preset"] == "linux-arm64-release":
                run["cases"]["api"]["status"] = "SKIPPED"
        skipped_linux = GATE.build_gate(skipped_inputs,
                                        repo_root=self.temp / "gate-repo")
        self.assertNotEqual(skipped_linux["decision"], "PASS")

        # A mock backend substituted for the expected execution backend fails.
        substituted_inputs = copy.deepcopy(inputs)
        for run in substituted_inputs["runs"]:
            if run["preset"] == "linux-arm64-debug":
                run["cases"]["tiny_cli"]["backend"] = "mock"
        substituted_mock = GATE.build_gate(
            substituted_inputs, repo_root=self.temp / "gate-repo")
        self.assertEqual(substituted_mock["decision"], "FAIL")

        # Structural rejections.
        bad_digest = copy.deepcopy(inputs)
        bad_digest["inputs"][0]["sha256"] = "0" * 64
        with self.assertRaises(GATE.ValidationError):
            GATE.build_gate(bad_digest, repo_root=self.temp / "gate-repo")

        conflict = copy.deepcopy(inputs)
        for run in conflict["runs"]:
            if run["preset"] == "linux-arm64-release":
                run["device_id"] = "different-device"
        with self.assertRaises(GATE.ValidationError):
            GATE.build_gate(conflict, repo_root=self.temp / "gate-repo")

        wrong_head = copy.deepcopy(inputs)
        wrong_head["runs"][0]["tested_commit"] = "c" * 40
        with self.assertRaises(GATE.ValidationError):
            GATE.build_gate(wrong_head, repo_root=self.temp / "gate-repo")

        reused = copy.deepcopy(inputs)
        reused["runs"][0]["cases"]["api"]["receipt_id"] = reused["runs"][1][
            "cases"]["api"]["receipt_id"]
        with self.assertRaises(GATE.ValidationError):
            GATE.build_gate(reused, repo_root=self.temp / "gate-repo")

        low_replay = copy.deepcopy(inputs)
        low_replay["replay_operations"] = 99999
        with self.assertRaises(GATE.ValidationError):
            GATE.build_gate(low_replay, repo_root=self.temp / "gate-repo")

        bad_package = copy.deepcopy(inputs)
        bad_package["predecessors"][0]["rows"][0]["status"] = "FAIL"
        with self.assertRaises(GATE.ValidationError):
            GATE.build_gate(bad_package, repo_root=self.temp / "gate-repo")

        # The optional historical rows are preserved, not lossily normalized.
        optional_ids = {row["id"]: row for row in valid["rows"]
                        if row.get("optional")}
        self.assertEqual(optional_ids["M1.07.performance"]["status"], "FAIL")
        self.assertEqual(optional_ids["M2.05.nightly"]["status"], "NOT_RUN")

    def test_cli_invocation(self):
        preset = "linux-arm64-debug"
        results = self.temp / "results" / preset
        proc = subprocess.run(
            [sys.executable, "-I", str(REPO_ROOT / "ci" / "check-m206.py"),
             "--preset", preset, "--results", str(results),
             "--repo-root", str(REPO_ROOT)],
            capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        summary = json.loads(proc.stdout)
        self.assertEqual(summary["status"], "PASS")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", default=str(REPO_ROOT))
    args, remainder = parser.parse_known_args()
    unittest.main(argv=[sys.argv[0]] + remainder, exit=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
