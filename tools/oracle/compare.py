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

"""Compare a CPU-decoder stage dump against the locked numerical oracle.

Offline tooling only: this script is never imported by the runtime. It joins
each dumped record with the oracle record of the same name and kind, evaluates
``abs(actual - ref) <= atol + rtol * abs(ref)`` for every ``float32`` stage
element, and writes a per-stage layer report naming the first divergence.

Commands::

    compare.py --dump DUMP --oracle ORACLE --out REPORT
    compare.py --check
"""

import argparse
import json
import math
import sys


SCHEMA_VERSION = 1
DEFAULT_PROFILE = "tiny-gqa"
RELATIVE_DENOMINATOR_FLOOR = 1e-12
TOP_K = 5
RECORD_KINDS = ("prefill", "decode")


class CompareError(ValueError):
    """Raised when the dump or oracle cannot be joined or compared."""


def read_json(path):
    """Load a JSON document, rejecting duplicate keys and non-finite numbers."""

    def unique_keys(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise CompareError(f"{path}: duplicate object key")
        return result

    def finite_float(text):
        value = float(text)
        if not math.isfinite(value):
            raise CompareError(f"{path}: non-finite JSON number")
        return value

    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(
                handle,
                object_pairs_hook=unique_keys,
                parse_float=finite_float,
                parse_constant=finite_float,
            )
    except CompareError:
        raise
    except OSError as error:
        raise CompareError(f"{path}: unable to read: {error}") from error
    except ValueError as error:
        raise CompareError(f"{path}: invalid JSON: {error}") from error


def top_indices(values, count):
    """Return the highest ``count`` positions, breaking ties by lowest index."""
    order = sorted(range(len(values)), key=lambda index: (-values[index], index))
    return order[:count]


def join_reference(record, index):
    """Find the oracle record matching a dump record by name and kind.

    Several decode records share a name, so when a key has multiple candidates
    the record's first position (its ``start_position`` in the oracle) breaks
    the tie. The match must be unique.
    """
    key = (record.get("name"), record.get("kind"))
    candidates = index.get(key)
    if not candidates:
        raise CompareError(f"no oracle record for {key[1]} {key[0]!r}")
    if len(candidates) == 1:
        return candidates[0]
    positions = record.get("positions") or []
    start = positions[0] if positions else None
    matches = [
        candidate
        for candidate in candidates
        if candidate.get("start_position") == start
    ]
    if len(matches) != 1:
        raise CompareError(
            f"ambiguous oracle record for {key[1]} {key[0]!r} at position {start}"
        )
    return matches[0]


def is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def check_values(values, field):
    if not all(is_number(value) for value in values):
        raise CompareError(f"{field} must contain only numbers")


def stage_accumulator(accumulators, stage):
    return accumulators.setdefault(
        stage,
        {
            "max_abs": 0.0,
            "scale": 0.0,
            "sum_squared": 0.0,
            "elements": 0,
            "passed": True,
        },
    )


def compare(dump, oracle):
    """Join a dump with the oracle and return the per-stage layer report."""
    if not isinstance(dump, dict) or not isinstance(oracle, dict):
        raise CompareError("dump and oracle must be JSON objects")
    profile = dump.get("profile", DEFAULT_PROFILE)
    records = dump.get("records")
    if not isinstance(records, list):
        raise CompareError("dump.records must be an array")

    tolerances = oracle.get("tolerances", {}).get("float32")
    if not isinstance(tolerances, dict):
        raise CompareError("oracle is missing tolerances.float32")
    stable_margin = oracle.get("greedy", {}).get("top1_margin_min")

    index = {}
    references = []
    for kind in RECORD_KINDS:
        entries = oracle.get(kind, [])
        if not isinstance(entries, list):
            raise CompareError(f"oracle.{kind} must be an array")
        for reference in entries:
            index.setdefault((reference.get("name"), kind), []).append(reference)
            references.append(reference)

    matched = set()
    accumulators = {}
    logits_summary = []
    first_divergence = None
    passed = True

    for record in records:
        if not isinstance(record, dict):
            raise CompareError("each dump record must be an object")
        name = record.get("name")
        kind = record.get("kind")
        if kind not in RECORD_KINDS:
            raise CompareError(f"record {name!r} has unknown kind {kind!r}")
        reference = join_reference(record, index)
        matched.add(id(reference))
        label = f"{kind} {name!r}"

        stages = record.get("stages")
        if not isinstance(stages, dict):
            raise CompareError(f"{label} is missing a stages object")
        reference_stages = reference.get("stages", {})
        if not isinstance(reference_stages, dict):
            raise CompareError(f"oracle {label} stages must be an object")
        missing_stages = sorted(set(reference_stages) - set(stages))
        if missing_stages:
            raise CompareError(
                f"dump {label} omits oracle stage(s): "
                + ", ".join(missing_stages)
            )

        for stage, actual in stages.items():
            if not isinstance(actual, list):
                raise CompareError(f"{label} stage {stage!r} must be an array")
            check_values(actual, f"{label} stage {stage!r}")
            if stage not in reference_stages:
                raise CompareError(f"oracle {label} is missing stage {stage!r}")
            expected = reference_stages[stage].get("float32")
            if not isinstance(expected, list):
                raise CompareError(
                    f"oracle {label} stage {stage!r} is missing the float32 column"
                )
            check_values(expected, f"oracle {label} stage {stage!r}")
            if stage not in tolerances:
                raise CompareError(
                    f"oracle is missing a float32 tolerance for {stage!r}"
                )
            atol = float(tolerances[stage]["atol"])
            rtol = float(tolerances[stage]["rtol"])
            accumulator = stage_accumulator(accumulators, stage)

            if len(actual) != len(expected):
                accumulator["passed"] = False
                passed = False
                if first_divergence is None:
                    first_divergence = {
                        "record": name,
                        "kind": kind,
                        "stage": stage,
                        "index": 0,
                    }
                continue

            for position, (value, target) in enumerate(zip(actual, expected)):
                difference = abs(value - target)
                accumulator["max_abs"] = max(accumulator["max_abs"], difference)
                accumulator["scale"] = max(accumulator["scale"], abs(target))
                accumulator["sum_squared"] += difference * difference
                accumulator["elements"] += 1
                if difference > atol + rtol * abs(target):
                    accumulator["passed"] = False
                    passed = False
                    if first_divergence is None:
                        first_divergence = {
                            "record": name,
                            "kind": kind,
                            "stage": stage,
                            "index": position,
                        }

        actual_logits = record.get("logits", [])
        if not isinstance(actual_logits, list):
            raise CompareError(f"{label} logits must be an array")
        check_values(actual_logits, f"{label} logits")
        if "logits" not in reference_stages:
            raise CompareError(f"oracle {label} is missing stage 'logits'")
        expected_logits = reference_stages["logits"].get("float32")
        if not isinstance(expected_logits, list):
            raise CompareError(
                f"oracle {label} stage 'logits' is missing the float32 column"
            )
        check_values(expected_logits, f"oracle {label} stage 'logits'")
        greedy = reference.get("greedy", {})
        expected_argmax = greedy.get("argmax")
        expected_margin = greedy.get("top1_margin")
        actual_argmax = record.get("argmax")
        top1_agreement = actual_argmax == expected_argmax
        overlap = len(
            set(top_indices(actual_logits, TOP_K))
            & set(top_indices(expected_logits, TOP_K))
        )
        stable = (
            stable_margin is not None
            and expected_margin is not None
            and expected_margin >= stable_margin
        )
        if stable and not top1_agreement:
            passed = False
            if first_divergence is None:
                first_divergence = {
                    "record": name,
                    "kind": kind,
                    "stage": "logits",
                    "index": expected_argmax,
                }
        logits_summary.append(
            {
                "record": name,
                "kind": kind,
                "positions": record.get("positions", []),
                "expected_argmax": expected_argmax,
                "actual_argmax": actual_argmax,
                "top1_agreement": top1_agreement,
                "top5_overlap": overlap,
                "margin": record.get("margin"),
                "expected_margin": expected_margin,
                "stable": stable,
            }
        )

    unmatched = [record for record in references if id(record) not in matched]
    if unmatched:
        names = ", ".join(
            sorted(
                {
                    f"{record.get('kind')} {record.get('name')!r}"
                    for record in unmatched
                }
            )
        )
        raise CompareError(f"dump does not cover oracle record(s): {names}")

    per_stage = {}
    for stage, accumulator in sorted(accumulators.items()):
        count = accumulator["elements"]
        per_stage[stage] = {
            "max_abs": accumulator["max_abs"],
            "max_rel": accumulator["max_abs"]
            / max(accumulator["scale"], RELATIVE_DENOMINATOR_FLOOR),
            "rms": math.sqrt(accumulator["sum_squared"] / count) if count else 0.0,
            "elements": count,
            "status": "PASS" if accumulator["passed"] else "FAIL",
        }

    return {
        "schema_version": SCHEMA_VERSION,
        "profile": profile,
        "status": "PASS" if passed else "FAIL",
        "per_stage": per_stage,
        "first_divergence": first_divergence,
        "logits": logits_summary,
    }


def self_check():
    """Run a two-record synthetic comparison and require the expected result."""
    try:
        # A one-dimensional stage keeps the expected divergence unambiguous.
        oracle = {
            "greedy": {"policy": "lowest-index-wins", "top1_margin_min": 0.25},
            "tolerances": {
                "float32": {
                    "embedding": {"atol": 1e-3, "rtol": 1e-3},
                    "logits": {"atol": 1e-3, "rtol": 1e-3},
                }
            },
            "prefill": [
                {
                    "name": "synthetic",
                    "kind": "prefill",
                    "start_position": 0,
                    "token_ids": [1, 2],
                    "positions": [0, 1],
                    "greedy": {"argmax": 0, "top1_margin": 1.0},
                    "stages": {
                        "embedding": {"float32": [1.0, 2.0]},
                        "logits": {"float32": [2.0, 1.0, 0.0]},
                    },
                }
            ],
            "decode": [
                {
                    "name": "synthetic",
                    "kind": "decode",
                    "start_position": 2,
                    "token_ids": [3],
                    "positions": [2],
                    "greedy": {"argmax": 1, "top1_margin": 1.0},
                    "stages": {
                        "embedding": {"float32": [3.0, 4.0]},
                        "logits": {"float32": [0.0, 2.0, 1.0]},
                    },
                }
            ],
        }
        dump = {
            "profile": "synthetic",
            "records": [
                {
                    "name": "synthetic",
                    "kind": "prefill",
                    "token_ids": [1, 2],
                    "positions": [0, 1],
                    "stages": {"embedding": [1.0, 2.0], "logits": [2.0, 1.0, 0.0]},
                    "logits": [2.0, 1.0, 0.0],
                    "argmax": 0,
                    "margin": 1.0,
                },
                {
                    "name": "synthetic",
                    "kind": "decode",
                    "token_ids": [3],
                    "positions": [2],
                    "stages": {"embedding": [3.0, 99.0], "logits": [0.0, 2.0, 1.0]},
                    "logits": [0.0, 2.0, 1.0],
                    "argmax": 1,
                    "margin": 1.0,
                },
            ],
        }

        report = compare(dump, oracle)
        expected = {
            "record": "synthetic",
            "kind": "decode",
            "stage": "embedding",
            "index": 1,
        }
        assert report["status"] == "FAIL", "divergent dump must fail"
        assert report["first_divergence"] == expected, (
            f"first divergence {report['first_divergence']} != {expected}"
        )
        assert report["per_stage"]["embedding"]["status"] == "FAIL", (
            "divergent stage must fail"
        )
        assert report["per_stage"]["logits"]["status"] == "PASS", (
            "agreeing stage must pass"
        )
        prefill, decode = report["logits"]
        assert prefill["top1_agreement"] is True, "prefill top-1 must agree"
        assert prefill["top5_overlap"] == 3, "prefill top-5 must overlap fully"
        assert decode["top1_agreement"] is True, "decode top-1 must agree"
    except (AssertionError, CompareError, KeyError) as error:
        print(f"compare.py --check: FAIL: {error}", file=sys.stderr)
        return 1
    print("compare.py --check: pass")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Compare a CPU-decoder dump against the frozen oracle."
    )
    parser.add_argument("--dump", help="path to the C++ --dump JSON")
    parser.add_argument("--oracle", help="path to fixtures/.../oracle/slices.json")
    parser.add_argument("--out", help="path for the layer report JSON")
    parser.add_argument(
        "--check", action="store_true", help="run the built-in self-test"
    )
    args = parser.parse_args(argv)

    if args.check:
        return self_check()

    missing = [
        name
        for name, value in (
            ("--dump", args.dump),
            ("--oracle", args.oracle),
            ("--out", args.out),
        )
        if not value
    ]
    if missing:
        parser.error("missing required argument(s): " + ", ".join(missing))

    try:
        dump = read_json(args.dump)
        oracle = read_json(args.oracle)
        report = compare(dump, oracle)
    except CompareError as error:
        print(f"compare.py: {error}", file=sys.stderr)
        return 2

    try:
        with open(args.out, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(report, indent=2, sort_keys=True))
            handle.write("\n")
    except OSError as error:
        print(f"compare.py: unable to write {args.out}: {error}", file=sys.stderr)
        return 2

    print(f"compare.py: {report['status']} -> {args.out}")
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
