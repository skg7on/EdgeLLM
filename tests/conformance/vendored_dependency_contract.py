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

"""T-M1-01.dependency: the vendored JSON parser is pinned and unmodified."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

EXPECTED_VERSION = "3.12.0"
EXPECTED_SOURCE = (
    "https://raw.githubusercontent.com/nlohmann/json/"
    "v3.12.0/single_include/nlohmann/json.hpp"
)
EXPECTED_PATH = "third_party/nlohmann_json/nlohmann/json.hpp"
EXPECTED_LICENSE = "third_party/nlohmann_json/LICENSE.MIT"
EXPECTED_PROVENANCE = "third_party/nlohmann_json/PROVENANCE.json"
M0_LOCK = "cmake/dependencies.lock.json"
M0_ENVIRONMENT = "artifacts/M0/M0.05/environment.json"


def fail(message):
    print(f"FAIL: {message}", file=sys.stderr)
    return 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", required=True)
    args = parser.parse_args()
    root = Path(args.repo_root)

    provenance_path = root / EXPECTED_PROVENANCE
    if not provenance_path.is_file():
        return fail(f"missing {EXPECTED_PROVENANCE}")
    entry = json.loads(provenance_path.read_text())
    if entry.get("version") != EXPECTED_VERSION:
        return fail(f"version {entry.get('version')!r} != {EXPECTED_VERSION!r}")
    if entry.get("source") != EXPECTED_SOURCE:
        return fail(f"source {entry.get('source')!r} != pinned URL")
    if entry.get("license") != "MIT":
        return fail(f"license {entry.get('license')!r} != 'MIT'")
    if entry.get("vendored_path") != EXPECTED_PATH:
        return fail(f"vendored_path {entry.get('vendored_path')!r} != {EXPECTED_PATH!r}")

    header = root / EXPECTED_PATH
    if not header.is_file():
        return fail(f"missing vendored header {EXPECTED_PATH}")
    actual = hashlib.sha256(header.read_bytes()).hexdigest()
    if actual != entry.get("single_header_sha256"):
        return fail(f"header sha256 {actual} != pin {entry.get('single_header_sha256')}")

    text = header.read_text(encoding="utf-8", errors="strict")
    if "version 3.12.0" not in text[:600]:
        return fail("vendored header does not declare version 3.12.0")
    if "SPDX-License-Identifier: MIT" not in text[:600]:
        return fail("vendored header does not carry the upstream MIT SPDX line")

    license_path = root / EXPECTED_LICENSE
    if not license_path.is_file():
        return fail(f"missing upstream license {EXPECTED_LICENSE}")
    if "Niels Lohmann" not in license_path.read_text(encoding="utf-8"):
        return fail("upstream license does not name Niels Lohmann")

    # M1.01 must not perturb the M0.05-bound dependency lock.
    m0 = json.loads((root / M0_ENVIRONMENT).read_text())
    recorded = m0.get("dependencies_lock", {}).get("sha256")
    current = hashlib.sha256((root / M0_LOCK).read_bytes()).hexdigest()
    if recorded != current:
        return fail(
            f"{M0_LOCK} sha256 {current} != M0.05-recorded {recorded}; "
            "do not modify the M0 dependency lock in M1.01"
        )

    print("PASS: vendored nlohmann/json 3.12.0 is pinned and unmodified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
