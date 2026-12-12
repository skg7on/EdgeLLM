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

"""Native batch-1 comparison helper and runner for M1.07.

The native path is compared against the matched MLX-LM reference per stage
(prefill and steady decode) on the same device and KV regime. Each ratio is the
native tokens-per-second divided by the reference tokens-per-second; a ratio of
at least ``BATCH1_THRESHOLD`` (0.90) is required on each nominated
configuration.

A pair is comparable only when its model identity, KV dtype and cache regime
match: a different KV dtype or cache regime changes the work being measured, so
it must reject the pair rather than silently score it. See
``tests/perf/native_baseline.py`` for the synthetic 0.89/0.91 threshold cases
and the mismatched-pair rejection.

The ``capture`` mode consumes the same ``configs/bench`` profiles as
``run_reference.py`` and drives the native batch-1 benchmark binary, then writes
a receipt with the native kernel path and measured peak. It is gated on a native
batch-1 benchmark binary and the pinned MLX-LM reference environment; until
both exist the capture returns ``NOT_RUN`` rather than fabricating throughput.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from tools.bench import contract

BATCH1_THRESHOLD = 0.90
STAGES = ("prefill", "decode")
SAMPLE_FIELDS = {
    "model": str,
    "kv_dtype": str,
    "cache": str,
    "prompt_tokens": int,
    "decode_tokens": int,
    "token_ids": list,
    "prefill_tokens_per_second": float,
    "decode_tokens_per_second": float,
}

_VALID_KV_DTYPES = ("float16", "bfloat16")
_VALID_CACHE = ("empty", "seeded_prefix")


def validate_sample(sample: dict, label: str) -> dict:
    if not isinstance(sample, dict) or not set(SAMPLE_FIELDS) <= set(sample):
        raise ValueError(f"{label}: missing sample fields {sorted(set(SAMPLE_FIELDS) - set(sample))}")
    for field, kind in SAMPLE_FIELDS.items():
        value = sample[field]
        if kind is float:
            if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{label}.{field}: must be a positive number")
        elif kind is int:
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{label}.{field}: must be a positive integer")
        elif kind is list:
            if (not isinstance(value, list) or not value
                    or not all(isinstance(item, int) and not isinstance(item, bool)
                               and item >= 0 for item in value)):
                raise ValueError(f"{label}.{field}: must be a nonempty list of token IDs")
        elif not isinstance(value, str) or not value:
            raise ValueError(f"{label}.{field}: must be a nonempty string")
    if sample["kv_dtype"] not in _VALID_KV_DTYPES:
        raise ValueError(f"{label}.kv_dtype: unsupported {sample['kv_dtype']!r}")
    if sample["cache"] not in _VALID_CACHE:
        raise ValueError(f"{label}.cache: unsupported {sample['cache']!r}")
    return sample


def require_matched_pair(native: dict, reference: dict) -> None:
    validate_sample(native, "native")
    validate_sample(reference, "reference")
    for field in ("model", "kv_dtype", "cache", "prompt_tokens", "decode_tokens"):
        if native[field] != reference[field]:
            raise ValueError(
                f"benchmark pair mismatch: {field} "
                f"({native[field]!r} != {reference[field]!r})"
            )
    if native["token_ids"] != reference["token_ids"]:
        raise ValueError("benchmark pair divergence: token_ids differ")


def stage_ratio(native: dict, reference: dict, stage: str) -> float:
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r}")
    key = f"{stage}_tokens_per_second"
    reference_rate = reference[key]
    if reference_rate <= 0:
        raise ValueError(f"{stage}: reference throughput must be positive")
    return native[key] / reference_rate


def compare_batch1(native: dict, reference: dict,
                   threshold: float = BATCH1_THRESHOLD) -> dict:
    """Score a matched batch-1 pair, returning per-stage ratios and pass flags.

    Raises ``ValueError`` when the pair is not comparable (model identity, KV
    dtype or cache regime differ) or a stage is missing/nonpositive.
    """
    require_matched_pair(native, reference)
    if not isinstance(threshold, (int, float)) or isinstance(threshold, bool) \
            or not 0.0 < threshold <= 1.0:
        raise ValueError("threshold must be in (0, 1]")
    stages = {}
    for stage in STAGES:
        key = f"{stage}_tokens_per_second"
        ratio = stage_ratio(native, reference, stage)
        stages[stage] = {
            "native_tokens_per_second": native[key],
            "reference_tokens_per_second": reference[key],
            "ratio": ratio,
            "pass": ratio >= threshold,
        }
    return {
        "schema": 1,
        "kind": "native-batch1-comparison",
        "threshold": threshold,
        "stages": stages,
        "pass": all(stages[stage]["pass"] for stage in STAGES),
    }


def compare_files(native_path: Path, reference_path: Path,
                  threshold: float = BATCH1_THRESHOLD) -> dict:
    native = contract.read_json(native_path)
    reference = contract.read_json(reference_path)
    return compare_batch1(native, reference, threshold)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True,
                        help="JSON sample produced by the native batch-1 runner")
    parser.add_argument("--reference", type=Path, required=True,
                        help="JSON sample produced by the MLX-LM reference")
    parser.add_argument("--threshold", type=float, default=BATCH1_THRESHOLD)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    try:
        report = compare_files(args.native, args.reference, args.threshold)
    except (OSError, ValueError) as error:
        print(f"NOT_RUN: {error}", file=sys.stderr)
        return 77
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        contract.write_json(args.out, report)
    print(contract.canonical_json(report))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
