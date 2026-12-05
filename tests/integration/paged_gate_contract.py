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

"""T-M0-05.contract: route selection and closeout validation.

The package mutation cases prove that a missing capacity, swapped route,
missing source or capture reference, C with hardware paging enabled, or an
unavailable row relabelled PASS is rejected by the offline validator.
"""

import importlib.util
import json
import shutil
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PACKAGE = REPO_ROOT / "artifacts" / "M0" / "M0.05"
CHECKS = (
    "api-and-ownership",
    "direct-parity",
    "write-isolation",
    "fence-and-reuse",
    "bounded-traffic",
    "trace-attribution",
)


def load_validator():
    path = REPO_ROOT / "tools" / "gates" / "m0_05.py"
    spec = importlib.util.spec_from_file_location("m0_05_gate", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def route_rows(route, status="PASS", target="apple-m5"):
    rows = []
    for check in CHECKS:
        rows.append(
            {
                "id": check,
                "route": route,
                "target": target,
                "required_for": route,
                "status": status,
                "evidence": f"probe-{route}-case.json#{check}",
                "reason": "" if status == "PASS" else "measured in the probe",
            }
        )
    return rows


class RouteSelectionContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gate = load_validator()

    def test_route_a_wins_when_both_routes_are_complete(self):
        rows = route_rows("A") + route_rows("B")
        self.assertEqual(self.gate.select_route(rows), "A")

    def test_route_b_wins_when_a_lacks_a_required_pass(self):
        rows = route_rows("A") + route_rows("B")
        rows[0]["status"] = "FAIL"
        self.assertEqual(self.gate.select_route(rows), "B")

    def test_route_c_when_neither_route_qualifies(self):
        rows = route_rows("A") + route_rows("B")
        rows[0]["status"] = "FAIL"
        rows[6]["status"] = "NOT_RUN"
        self.assertEqual(self.gate.select_route(rows), "C")

    def test_a_standalone_metal_control_result_is_ignored(self):
        rows = route_rows("metal-control") + route_rows("A", status="FAIL")
        self.assertEqual(self.gate.select_route(rows), "C")

    def test_duplicate_or_conflicting_rows_are_rejected(self):
        rows = route_rows("B")
        duplicate = dict(rows[0])
        duplicate["status"] = "FAIL"
        rows.append(duplicate)
        with self.assertRaises(ValueError):
            self.gate.select_route(rows)

    def test_mixed_targets_do_not_qualify_a_route(self):
        rows = route_rows("A")
        rows[0]["target"] = "another-host"
        rows += route_rows("B")
        self.assertEqual(self.gate.select_route(rows), "B")

    def test_missing_required_check_does_not_qualify_a_route(self):
        rows = route_rows("A")[:-1] + route_rows("B")
        self.assertEqual(self.gate.select_route(rows), "B")


class CloseoutContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gate = load_validator()

    def setUp(self):
        self._temporary = tempfile.TemporaryDirectory()
        self.package = Path(self._temporary.name) / "M0.05"
        shutil.copytree(PACKAGE, self.package)

    def tearDown(self):
        self._temporary.cleanup()

    def mutate_json(self, name, transform):
        path = self.package / name
        payload = json.loads(path.read_text())
        transform(payload)
        path.write_text(json.dumps(payload, indent=2) + "\n")

    def test_real_package_passes(self):
        self.gate.validate_closeout(self.package)

    def test_missing_capacity_is_rejected(self):
        path = self.package / "capacity-sweep.jsonl"
        lines = [
            line
            for line in path.read_text().splitlines()
            if line.strip() and json.loads(line)["capacity"] != 8192
        ]
        path.write_text("\n".join(lines) + "\n")
        with self.assertRaises(ValueError):
            self.gate.validate_closeout(self.package)

    def test_swapped_route_is_rejected(self):
        self.mutate_json(
            "gate.json", lambda payload: payload.__setitem__("selected_route", "A")
        )
        self.mutate_json(
            "capability-matrix.json",
            lambda payload: payload.__setitem__("paging_route", "A"),
        )
        with self.assertRaises(ValueError):
            self.gate.validate_closeout(self.package)

    def test_missing_source_reference_is_rejected(self):
        self.mutate_json(
            "environment.json",
            lambda payload: payload["sources"].pop(0),
        )
        with self.assertRaises(ValueError):
            self.gate.validate_closeout(self.package)

    def test_missing_capture_reference_is_rejected(self):
        self.mutate_json(
            "trace-reference.json", lambda payload: payload["captures"].pop(0)
        )
        with self.assertRaises(ValueError):
            self.gate.validate_closeout(self.package)

    def test_route_c_with_hardware_paging_is_rejected(self):
        self.mutate_json(
            "gate.json",
            lambda payload: (
                payload.__setitem__("selected_route", "C"),
                payload.__setitem__(
                    "rows",
                    route_rows("A", status="FAIL") + route_rows("B", status="FAIL"),
                ),
            ),
        )
        self.mutate_json(
            "capability-matrix.json",
            lambda payload: (
                payload.__setitem__("paging_route", "C"),
                payload.__setitem__("hardware_paging_enabled", True),
                payload.__setitem__("m4_physical_eligible", False),
            ),
        )
        with self.assertRaises(ValueError):
            self.gate.validate_closeout(self.package)

    def test_unavailable_row_relabelled_pass_is_rejected(self):
        def transform(payload):
            for row in payload["rows"]:
                if row["route"] == "A" and row["id"] == "api-and-ownership":
                    row["status"] = "PASS"
                    row["reason"] = ""

        self.mutate_json("gate.json", transform)
        with self.assertRaises(ValueError):
            self.gate.validate_closeout(self.package)

    def test_duplicate_rows_are_rejected(self):
        def transform(payload):
            payload["rows"].append(dict(payload["rows"][-1]))

        self.mutate_json("gate.json", transform)
        with self.assertRaises(ValueError):
            self.gate.validate_closeout(self.package)

    def test_bulk_trace_payload_is_rejected(self):
        bulk = self.package / "route-b.gputrace-cap8.gputrace"
        bulk.mkdir()
        (bulk / "capture").write_text("bulk")
        with self.assertRaises(ValueError):
            self.gate.validate_closeout(self.package)


if __name__ == "__main__":
    unittest.main(verbosity=2)
