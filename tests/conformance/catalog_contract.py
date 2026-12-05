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

"""T-M0-06.catalog: the v0.1 catalog is complete, unique and acyclic."""

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CATALOG = REPO_ROOT / "configs" / "gates" / "v0.1.json"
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


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    try:
        payload = json.loads(CATALOG.read_text())
    except OSError as error:
        print(f"T-M0-06.catalog: FAIL: cannot read {CATALOG}: {error}",
              file=sys.stderr)
        return 1
    except json.JSONDecodeError as error:
        print(f"T-M0-06.catalog: FAIL: {error}", file=sys.stderr)
        return 1

    try:
        require(payload.get("schema") == 1, "catalog schema is not 1")
        profiles = payload.get("release_profiles")
        require(isinstance(profiles, list) and len(profiles) == 5,
                "expected five release profiles")
        profile_sets = payload.get("profile_sets", {})
        target_sets = payload.get("target_sets", {})
        packages = payload.get("work_packages")
        require(isinstance(packages, list), "work_packages is not a list")
        require(len(packages) == 48, f"expected 48 packages, got {len(packages)}")

        ids = [package.get("id") for package in packages]
        require(len(set(ids)) == 48, "duplicate work-package ID")
        require(set(ids) == set(EXPECTED_IDS), "work-package ID set is incomplete")

        acceptance = []
        for package in packages:
            package_id = package["id"]
            require(package.get("title"), f"{package_id} has no title")
            require(isinstance(package.get("owners"), list)
                    and package["owners"], f"{package_id} has no owners")
            require(set(package["owners"]) <= {"A", "B", "C"},
                    f"{package_id} has an unknown owner")
            require(isinstance(package.get("requires"), list),
                    f"{package_id} has no requires list")
            require(package["requires"] != [package_id],
                    f"{package_id} requires itself")
            expected_acceptance = ["T-" + package_id.replace(".", "-")]
            require(package.get("acceptance") == expected_acceptance,
                    f"{package_id} acceptance is not {expected_acceptance}")
            acceptance.extend(package["acceptance"])
            require(package.get("evidence") ==
                    f"artifacts/{package_id.split('.')[0]}/{package_id}/",
                    f"{package_id} evidence path is not canonical")
            require(isinstance(package.get("profiles"), (str, list)),
                    f"{package_id} has no profiles")
            require(isinstance(package.get("targets"), (str, list)),
                    f"{package_id} has no targets")
            for dependency in package["requires"]:
                require(dependency in ids,
                        f"{package_id} requires unknown {dependency}")
            for dependency, reason in package.get("conditional_requires", {}).items():
                require(dependency in ids,
                        f"{package_id} conditionally requires unknown {dependency}")
                require(isinstance(reason, str) and reason.strip(),
                        f"{package_id} conditional requirement has no reason")

        require(len(set(acceptance)) == len(acceptance),
                "duplicate acceptance ID")

        for name in ("all", "dense", "paged", "spec", "vendor"):
            require(name in profile_sets, f"missing profile set {name}")
            require(set(profile_sets[name]) <= set(profiles),
                    f"profile set {name} has an unknown profile")
        for name in ("mac", "portable"):
            require(name in target_sets, f"missing target set {name}")

        graph = {
            package["id"]: set(package["requires"])
            | set(package.get("conditional_requires", {}))
            for package in packages
        }
        state = {}

        def visit(node, stack):
            if state.get(node) == 1:
                raise ValueError(
                    "dependency cycle: " + " -> ".join(stack + [node]))
            if state.get(node) == 2:
                return
            state[node] = 1
            for dependency in sorted(graph[node]):
                visit(dependency, stack + [node])
            state[node] = 2

        for node in sorted(graph):
            visit(node, [])
    except ValueError as error:
        print(f"T-M0-06.catalog: FAIL: {error}", file=sys.stderr)
        return 1

    print("T-M0-06.catalog: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
