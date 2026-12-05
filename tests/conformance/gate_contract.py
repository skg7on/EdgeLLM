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

"""T-M0-06.contract: catalog and candidate validation.

The mutation cases prove that a duplicate acceptance ID, an unknown
prerequisite, a cycle, a missing mandatory receipt, a wrong target, a
NOT_RUN relabelled as PASS, or a route C candidate with hardware paging
enabled is rejected. The unmutated route C fixture must qualify for the
dense profile at M0.
"""

import copy
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
CATALOG_PATH = REPO_ROOT / "configs" / "gates" / "v0.1.json"
CANDIDATE_PATH = (
    REPO_ROOT / "fixtures" / "gates" / "route-c-dense" / "candidate.json"
)


def load_validator():
    path = REPO_ROOT / "tools" / "gates" / "validate.py"
    spec = importlib.util.spec_from_file_location("gate_validator", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class CatalogContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.validator = load_validator()
        cls.catalog = json.loads(CATALOG_PATH.read_text())

    def test_real_catalog_validates(self):
        self.validator.validate_catalog(self.catalog)

    def test_duplicate_acceptance_is_rejected(self):
        catalog = copy.deepcopy(self.catalog)
        catalog["work_packages"][1]["acceptance"] = ["T-M0-01"]
        with self.assertRaisesRegex(ValueError, "duplicate acceptance"):
            self.validator.validate_catalog(catalog)

    def test_unknown_prerequisite_is_rejected(self):
        catalog = copy.deepcopy(self.catalog)
        catalog["work_packages"][1]["requires"].append("M9.99")
        with self.assertRaisesRegex(ValueError, "unknown M9.99"):
            self.validator.validate_catalog(catalog)

    def test_cycle_is_rejected(self):
        catalog = copy.deepcopy(self.catalog)
        catalog["work_packages"][0]["requires"] = ["M0.06"]
        with self.assertRaisesRegex(ValueError, "cycle"):
            self.validator.validate_catalog(catalog)


class CandidateContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.validator = load_validator()
        cls.catalog = json.loads(CATALOG_PATH.read_text())
        cls.candidate = json.loads(CANDIDATE_PATH.read_text())

    def evaluate(self, candidate, profile="dense-stable", milestone="M0"):
        return self.validator.evaluate_candidate(
            self.catalog,
            candidate,
            profile=profile,
            milestone=milestone,
            evidence_root=REPO_ROOT,
        )

    def test_route_c_dense_candidate_qualifies(self):
        result = self.evaluate(self.candidate)
        self.assertEqual(result["decision"], "PASS")
        self.assertEqual(result["profile"], "dense-stable")
        self.assertEqual(result["target"], "apple-m5")
        self.assertEqual(result["acceptance_ids"], 6)

    def test_missing_hardware_receipt_is_rejected(self):
        candidate = copy.deepcopy(self.candidate)
        candidate["rows"] = [
            row for row in candidate["rows"] if row["package"] != "M0.02"
        ]
        with self.assertRaisesRegex(ValueError, "missing required receipt.*M0.02"):
            self.evaluate(candidate)

    def test_wrong_target_is_rejected(self):
        candidate = copy.deepcopy(self.candidate)
        for row in candidate["rows"]:
            if row["package"] == "M0.02":
                row["target"] = "linux-arm64"
        with self.assertRaisesRegex(ValueError, "M0.02.*expected apple-m5"):
            self.evaluate(candidate)

    def test_not_run_is_not_pass(self):
        candidate = copy.deepcopy(self.candidate)
        for row in candidate["rows"]:
            if row["package"] == "M0.01":
                row["status"] = "NOT_RUN"
                row["reason"] = "no receipt"
        with self.assertRaisesRegex(ValueError, "M0.01.*NOT_RUN"):
            self.evaluate(candidate)

    def test_route_c_cannot_enable_hardware_paging(self):
        candidate = copy.deepcopy(self.candidate)
        candidate["paging"]["hardware_paging_enabled"] = True
        with self.assertRaisesRegex(ValueError, "route C cannot enable"):
            self.evaluate(candidate)

    def test_documented_route_c_forbids_hidden_hardware_paging(self):
        candidate = copy.deepcopy(self.candidate)
        candidate["paging"].pop("selected_route")
        candidate["paging"]["hardware_paging_enabled"] = True
        with self.assertRaisesRegex(ValueError, "route C cannot enable"):
            self.evaluate(candidate)

    def test_route_c_requires_documented_decision(self):
        candidate = copy.deepcopy(self.candidate)
        for row in candidate["rows"]:
            if row["package"] == "M0.05":
                row["evidence"] = (
                    "fixtures/gates/route-c-dense/evidence/M0.05-unspecified.json"
                    "#T-M0-05"
                )
        with self.assertRaisesRegex(
                ValueError, "route decision is missing or invalid"):
            self.evaluate(candidate)

    def test_unknown_target_is_rejected(self):
        candidate = copy.deepcopy(self.candidate)
        candidate["target"] = "intel-x86"
        for row in candidate["rows"]:
            row["target"] = "intel-x86"
        with self.assertRaisesRegex(ValueError, "intel-x86"):
            self.evaluate(candidate)

    def test_target_unsupported_by_package_is_rejected(self):
        candidate = copy.deepcopy(self.candidate)
        candidate["target"] = "linux-arm64"
        for row in candidate["rows"]:
            row["target"] = "linux-arm64"
        with self.assertRaisesRegex(ValueError, "M0.02.*linux-arm64"):
            self.evaluate(candidate)

    def test_receipt_from_another_package_is_rejected(self):
        candidate = copy.deepcopy(self.candidate)
        for row in candidate["rows"]:
            if row["package"] == "M0.01":
                row["evidence"] = (
                    "fixtures/gates/route-c-dense/evidence/M0.02.json#T-M0-02"
                )
        with self.assertRaisesRegex(ValueError, "resolves to row"):
            self.evaluate(candidate)

    def test_bare_evidence_path_is_rejected(self):
        candidate = copy.deepcopy(self.candidate)
        for row in candidate["rows"]:
            if row["package"] == "M0.01":
                row["evidence"] = (
                    "fixtures/gates/route-c-dense/evidence/M0.01.json"
                )
        with self.assertRaisesRegex(ValueError, "missing a row receipt"):
            self.evaluate(candidate)

    def test_paged_profile_requires_m4_rows(self):
        candidate = copy.deepcopy(self.candidate)
        candidate["profile"] = "paged-experimental"
        with self.assertRaisesRegex(ValueError, "missing required receipt.*M4.01"):
            self.evaluate(
                candidate, profile="paged-experimental", milestone="M4"
            )


class RollupContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.validator = load_validator()
        cls.catalog = json.loads(CATALOG_PATH.read_text())

    def synthetic_repo(self, root, m0_05_gate, m0_01_target="apple-m5"):
        root = Path(root)
        catalog_dir = root / "configs" / "gates"
        catalog_dir.mkdir(parents=True)
        (catalog_dir / "v0.1.json").write_text(CATALOG_PATH.read_text())
        for package in ("M0.01", "M0.02", "M0.03", "M0.04", "M0.06"):
            gate_dir = root / "artifacts" / "M0" / package
            gate_dir.mkdir(parents=True)
            (gate_dir / "receipt.json").write_text("{}\n")
            row_target = (
                m0_01_target if package == "M0.01" else "apple-m5")
            gate = {
                "work_package": package,
                "decision": "PASS",
                "rows": [
                    {
                        "id": f"T-{package}",
                        "target": row_target,
                        "status": "PASS",
                        "evidence": "receipt.json",
                    }
                ],
            }
            (gate_dir / "gate.json").write_text(json.dumps(gate))
        gate_dir = root / "artifacts" / "M0" / "M0.05"
        gate_dir.mkdir(parents=True)
        (gate_dir / "receipt.json").write_text("{}\n")
        (gate_dir / "gate.json").write_text(json.dumps(m0_05_gate))
        return root

    def test_rollup_rejects_selected_route_not_run(self):
        gate = {
            "work_package": "M0.05",
            "decision": "PASS",
            "selected_route": "B",
            "rows": [
                {"id": "T-M0-05", "route": "A", "status": "FAIL",
                 "target": "apple-m5", "evidence": "receipt.json"},
                {"id": "T-M0-05", "route": "B", "status": "NOT_RUN",
                 "required": False, "target": "apple-m5",
                 "evidence": "receipt.json"},
            ],
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            root = self.synthetic_repo(temp_dir, gate)
            with mock.patch.object(
                    self.validator, "_package_checks",
                    lambda package, repo_root: None):
                with self.assertRaisesRegex(ValueError, "M0.05.*NOT_RUN"):
                    self.validator.build_rollup(
                        self.catalog, root, "test-revision", write=False)

    def test_rollup_requires_selected_route(self):
        gate = {
            "work_package": "M0.05",
            "decision": "PASS",
            "rows": [
                {"id": "T-M0-05", "route": "A", "status": "PASS",
                 "target": "apple-m5", "evidence": "receipt.json"},
            ],
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            root = self.synthetic_repo(temp_dir, gate)
            with mock.patch.object(
                    self.validator, "_package_checks",
                    lambda package, repo_root: None):
                with self.assertRaisesRegex(ValueError, "selected_route"):
                    self.validator.build_rollup(
                        self.catalog, root, "test-revision", write=False)

    def test_rollup_rejects_unknown_row_target(self):
        gate = {
            "work_package": "M0.05",
            "decision": "PASS",
            "selected_route": "B",
            "rows": [
                {"id": "T-M0-05", "route": "B", "status": "PASS",
                 "target": "apple-m5", "evidence": "receipt.json"},
            ],
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            root = self.synthetic_repo(
                temp_dir, gate, m0_01_target="intel-x86")
            with mock.patch.object(
                    self.validator, "_package_checks",
                    lambda package, repo_root: None):
                with self.assertRaisesRegex(ValueError, "intel-x86"):
                    self.validator.build_rollup(
                        self.catalog, root, "test-revision", write=False)

    @unittest.skipUnless(
        (REPO_ROOT / "artifacts/M0/gate.json").is_file(),
        "artifacts/M0/gate.json is generated after the Linux ARM64 run",
    )
    def test_checked_in_m0_gate_matches_rollup(self):
        generated = self.validator.build_rollup(
            self.catalog, REPO_ROOT, "test-revision", write=False
        )
        checked = json.loads((REPO_ROOT / "artifacts/M0/gate.json").read_text())
        generated_rows = {
            (row["work_package"], row["id"], row["status"])
            for row in generated["rows"]
        }
        checked_rows = {
            (row["work_package"], row["id"], row["status"])
            for row in checked["rows"]
        }
        self.assertEqual(generated_rows, checked_rows)
        self.assertEqual(
            generated["catalog"]["sha256"], checked["catalog"]["sha256"]
        )
        self.assertEqual(generated["decision"], "PASS")
        self.assertEqual(checked["decision"], "PASS")


class PackageCheckContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.validator = load_validator()

    def test_m0_06_package_check_rejects_missing_row(self):
        gate = json.loads(
            (REPO_ROOT / "artifacts/M0/M0.06/gate.json").read_text())
        gate["rows"] = [
            row for row in gate["rows"] if row["id"] != "mock-events"
        ]
        with tempfile.TemporaryDirectory() as temp_dir:
            gate_dir = Path(temp_dir) / "artifacts" / "M0" / "M0.06"
            gate_dir.mkdir(parents=True)
            (gate_dir / "gate.json").write_text(json.dumps(gate))
            with self.assertRaisesRegex(ValueError, "incomplete"):
                self.validator._package_checks("M0.06", Path(temp_dir))


if __name__ == "__main__":
    unittest.main(verbosity=2)
