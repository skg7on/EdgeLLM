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

"""Freeze SLOs and verify cohort summaries from the original capture files."""

from collections import Counter
from pathlib import Path
from statistics import median

from tools.bench import contract, workloads


def _required(path: Path, sha256: str, field: str) -> Path:
    if contract.file_digest(path) != sha256:
        raise ValueError(f"{path}: {field} mismatch")
    return path


def _local_file(directory: Path, filename: str) -> Path:
    if not isinstance(filename, str) or Path(filename).name != filename or filename in (".", ".."):
        raise ValueError(f"{directory}: invalid evidence filename")
    return directory / filename


def _journal(directory, receipt):
    return contract.load_jsonl(_required(
        _local_file(directory, receipt["events"]), receipt["event_sha256"], "event_sha256"
    ))


def comparable_device(device: dict) -> dict:
    result = {key: value for key, value in device.items() if key != "power_settings"}
    power_settings = device.get("power_settings")
    if power_settings:
        performance_keys = {"lowpowermode", "highpowermode", "powermode", "gpuswitch"}
        settings = (line.split(maxsplit=1) for line in power_settings.splitlines())
        result["performance_settings"] = {
            words[0]: words[1] for words in settings
            if len(words) == 2 and words[0] in performance_keys
        }
    return result


def load_series(root: Path, slo=None) -> tuple[dict, list[dict]]:
    workload_path = root / "workload.json"
    if not workload_path.exists():
        workload_path = root / "preflight/workload.json"
    workload = contract.read_json(workload_path)
    workloads.validate_workload(workload)
    runs = []
    journals = set()
    sources = sorted(path for path in root.iterdir() if path.is_dir() and path.name.startswith("r"))
    if not sources:
        raise ValueError(f"{root}: no measured run directories")
    for directory in sources:
        receipt_path = directory / "receipt.json"
        receipt = contract.read_json(receipt_path)
        raw = _journal(directory, receipt)
        metrics = contract.summarize_replay(raw, workload, slo)
        if receipt["event_sha256"] in journals:
            raise ValueError(f"{directory}: duplicate measured journal")
        journals.add(receipt["event_sha256"])
        if receipt["run_id"] != directory.name:
            raise ValueError(f"{directory}: run_id does not match its directory")

        env_path = _required(directory / "environment.json", receipt["environment_sha256"], "environment_sha256")
        environment = contract.read_json(env_path)
        contract.assert_matched(environment["device"], receipt["device"])
        identity = {key: environment[key] for key in ("requirements_sha256", "wheels", "source_sha256",
                                                       "profile_sha256", "platform", "sdk", "python")}
        phases = {}
        for phase in ("first_execution", "warmup"):
            records = _journal(directory, receipt[phase])
            phases[phase] = contract.summarize_replay(
                records, workloads.phase_workload(workload, warmup=phase == "warmup"), None
            )["wall_ns"]
        runs.append({"receipt": {**receipt, "capture_identity": identity},
                     "receipt_sha256": contract.file_digest(receipt_path),
                     "metrics": metrics, "phase_wall_ns": phases})
    _verify_preflight(root, workload, runs)
    return workload, runs


def _verify_preflight(root, workload, runs):
    directory = root / "preflight"
    profile = workloads.load_profile(directory / "profile.json")
    model_path = (workloads.ROOT / profile["model_lock"]).resolve()
    if not model_path.is_relative_to(workloads.ROOT):
        raise ValueError("preflight model lock must identify a checkout fixture")
    model = contract.read_json(model_path)
    pool = contract.read_json(directory / "token-pool.json")
    expected, fixture = workloads.build_workload(profile, workload["cohort"], model, pool)
    contract.assert_matched(expected, workload)
    workloads.validate_fixture(workload, fixture)
    preflight = contract.read_json(directory / "preflight.json")
    contract.assert_matched(
        {"status": "PASS", "kv_dtype": workload["kv_dtype"], "layers": workload["model"]["layers"],
         "context": workload["context"], "actively_probed": workload["batch"],
         "fixed_output_tokens": 3, "prefix_checked": bool(workload["cache"]["offset"])},
        {key: preflight.get(key) for key in ("status", "kv_dtype", "layers", "context",
                                            "actively_probed", "fixed_output_tokens", "prefix_checked")},
    )
    if workload["adapter"] == "batch" and not preflight["jointly_emitting_steps"]:
        raise ValueError("preflight did not prove jointly emitted batch tokens")
    for run in runs:
        receipt = run["receipt"]
        identity = receipt["capture_identity"]
        if identity["requirements_sha256"] != preflight["requirements_sha256"]:
            raise ValueError("preflight and capture have different requirements_sha256")
        device = receipt["device"]
        preflight_device = preflight["device"]
        contract.assert_matched(
            {"name": preflight_device["device_name"], "architecture": preflight_device["architecture"],
             "memory_size": preflight_device["memory_size"]},
            {key: device.get(key) for key in ("name", "architecture", "memory_size")},
        )


def _check_series(runs: list[dict], workload: dict) -> None:
    adapter = workload["adapter"]
    expected = 10 if adapter == "single" else 5 if adapter == "batch" else None
    if expected is None or len(runs) < expected or len(runs) < workload["repetitions"]:
        raise ValueError("insufficient equivalent measured repetitions")
    identifiers = set()
    first_identity = None
    for run in runs:
        receipt = run["receipt"]
        for field, value in (
            ("schema", 1), ("kind", "receipt"), ("phase", "measured"), ("status", "PASS"),
            ("adapter", adapter), ("workload_sha256", workload["workload_sha256"]),
        ):
            if receipt.get(field) != value:
                raise ValueError(f"{receipt.get('run_id', '?')}: wrong receipt {field}")
        run_id = receipt["run_id"]
        if run_id in identifiers:
            raise ValueError(f"duplicate run_id: {run_id}")
        identifiers.add(run_id)
        identity = {key: receipt[key] for key in ("device", "boundary", "capture_identity")}
        identity["device"] = comparable_device(identity["device"])
        synthetic = identity["device"]["name"] == "synthetic"
        if synthetic != (workload["cohort"] == "synthetic"):
            raise ValueError("synthetic runs cannot qualify a target cohort")
        if not synthetic:
            metrics = run["metrics"]
            if not identity["device"].get("power"):
                raise ValueError(f"{run_id}: missing observed power source")
            if metrics["short"] or metrics["cancelled"] or metrics["error"]:
                raise ValueError(f"{run_id}: unexpected terminal outcome")
            if receipt.get("kv_dtype") != workload.get("kv_dtype") or receipt.get(
                    "kv_verified_layers") != workload["model"]["layers"]:
                raise ValueError(f"{run_id}: unverified KV dtype or layers")
            offsets = {row["id"]: workload["prompt_lengths"][row["id"]] + row["max_tokens"]
                       for row in workload["requests"]}
            completed = sorted({offsets[key] for key, row in metrics["requests"].items()
                                if row["disposition"] == "completed"})
            if receipt["kv_verified_offsets"] != completed:
                raise ValueError(f"{run_id}: observed KV offsets disagree with completed requests")
            capacity = metrics["capacity"]
            contract.assert_matched(capacity, {key: receipt.get(key) for key in capacity})
            if (adapter == "batch" and workload["cap_bytes"] is None
                    and (capacity["max_active"] < 2 or not capacity["jointly_emitting_steps"])):
                raise ValueError(f"{run_id}: no jointly emitted batch tokens")
        if first_identity is None:
            first_identity = identity
        contract.assert_matched(first_identity, identity)


def derive_slo(runs, workload: dict) -> dict:
    runs = list(runs)
    _check_series(runs, workload)
    samples = [
        values for run in runs for values in run["metrics"]["requests"].values()
        if values["p95_itl_ns"] is not None and values["ttft_ns"] is not None
        and values["emitted"] >= 2 and values["disposition"] == "completed"
    ]
    if not samples:
        raise ValueError("no eligible full completions for SLO calibration")
    lock = {
        "schema": 1, "kind": "slo", "cohort": workload["cohort"],
        "workload_sha256": workload["workload_sha256"],
        "calibration_sha256": contract.digest([run["receipt_sha256"] for run in runs]),
        "calibration_receipts": [run["receipt_sha256"] for run in runs],
        "ttft_ns": contract.nearest_rank([row["ttft_ns"] for row in samples], 95),
        "p95_itl_ns": contract.nearest_rank([row["p95_itl_ns"] for row in samples], 95),
        "samples": len(samples),
    }
    lock["slo_sha256"] = contract.digest(lock)
    return lock


def _stats(values) -> dict:
    values = sorted(value for value in values if value is not None)
    if not values:
        return {"n": 0, "p50": None, "p95": None, "p99": None, "median": None,
                "min": None, "max": None}
    return {
        "n": len(values), "p50": values[(len(values) + 1) // 2 - 1],
        "p95": values[(95 * len(values) + 99) // 100 - 1],
        "p99": values[(99 * len(values) + 99) // 100 - 1],
        "median": median(values), "min": values[0], "max": values[-1],
    }


def summarize_cohort(runs, workload: dict, slo: dict | None) -> dict:
    runs = list(runs)
    _check_series(runs, workload)
    if slo is not None:
        contract.assert_matched(
            {"cohort": workload["cohort"], "workload_sha256": workload["workload_sha256"]},
            {key: slo.get(key) for key in ("cohort", "workload_sha256")},
        )
        if slo.get("slo_sha256") != contract.digest({key: value for key, value in slo.items()
                                                   if key != "slo_sha256"}):
            raise ValueError("slo_sha256: SLO lock mismatch")
        if slo["calibration_sha256"] != contract.digest([run["receipt_sha256"] for run in runs]):
            raise ValueError("calibration_sha256: receipt series differs from the frozen calibration")
    totals = Counter()
    reasons = Counter()
    series = []
    values = {key: [] for key in ("ttft_ns", "admission_delay_ns", "itl_ns", "p95_itl_ns", "tpot_ns",
                                 "prefill_to_first_ns", "batch1_prefill_tokens_per_second",
                                 "decode_tokens_per_second", "arrival_lateness_ns", "goodput_rps", "wall_ns",
                                 "output_tokens_per_wall_second", "prompt_tokens_per_wall_second",
                                 "mlx_peak_bytes", "os_peak_sampled_footprint_bytes",
                                 "cold_load_ns", "seed_ns", "first_execution_ns", "warmup_ns")}
    starts = {row["id"]: row["cache"]["offset"] for row in workload["requests"]}
    for run in runs:
        metrics, receipt = run["metrics"], run["receipt"]
        for key in ("arrivals", "completed", "short", "rejected", "cancelled", "error", "qualifying", "slo_misses"):
            if metrics[key] is not None:
                totals[key] += metrics[key]
        reasons.update(metrics["by_reason"])
        prompt_tokens = output_tokens = 0
        for request_id, request in metrics["requests"].items():
            for key in ("ttft_ns", "admission_delay_ns", "p95_itl_ns", "tpot_ns",
                        "prefill_to_first_ns", "decode_tokens_per_second", "arrival_lateness_ns"):
                values[key].append(request[key])
            values["itl_ns"].extend(request["itl_ns"])
            output_tokens += request["emitted"]
            if request["emitted"]:
                processed_prompt = workload["prompt_lengths"][request_id] - starts[request_id]
                prompt_tokens += processed_prompt
                if workload["adapter"] == "single" and request["prefill_to_first_ns"]:
                    values["batch1_prefill_tokens_per_second"].append(processed_prompt * 1e9 / request["prefill_to_first_ns"])
        for key in ("goodput_rps", "wall_ns"):
            values[key].append(metrics[key])
        values["output_tokens_per_wall_second"].append(output_tokens * 1e9 / metrics["wall_ns"])
        values["prompt_tokens_per_wall_second"].append(prompt_tokens * 1e9 / metrics["wall_ns"])
        for key in ("mlx_peak_bytes", "os_peak_sampled_footprint_bytes", "cold_load_ns", "seed_ns"):
            values[key].append(receipt.get(key))
        values["first_execution_ns"].append(run["phase_wall_ns"]["first_execution"])
        values["warmup_ns"].append(run["phase_wall_ns"]["warmup"])
        series.append({
            "run_id": receipt["run_id"], "receipt_sha256": run["receipt_sha256"],
            "arrivals": metrics["arrivals"], "qualifying": metrics["qualifying"],
            "goodput_rps": metrics["goodput_rps"], "jointly_emitting_steps": receipt["jointly_emitting_steps"],
        })
    statistics = {key: _stats(samples) for key, samples in values.items()}
    sample_counts = {key: info["n"] for key, info in statistics.items()}
    return {
        "schema": 1, "kind": "summary", "cohort": workload["cohort"], "adapter": workload["adapter"],
        "workload_sha256": workload["workload_sha256"], "slo_sha256": slo["slo_sha256"] if slo else None,
        "status": "PASS", "measurement_role": "calibration", "repetitions": len(runs),
        "sample_counts": sample_counts, "ttft_p99_qualification": (
            "sample_target_met" if sample_counts["ttft_ns"] >= 1000 else "insufficient_samples"),
        "totals": dict(totals), "terminal_reasons": dict(reasons), "statistics": statistics, "runs": series,
    }


def verify_evidence(directory: Path) -> None:
    workload, runs = load_series(directory)
    expected_slo = derive_slo(runs, workload)
    actual_slo = contract.read_json(directory / "slo.json")
    contract.assert_matched(expected_slo, actual_slo)
    workload, scored_runs = load_series(directory, actual_slo)
    expected = summarize_cohort(scored_runs, workload, actual_slo)
    contract.assert_matched(expected, contract.read_json(directory / "summary.json"))


def report(args) -> int:
    if args.raw is None:
        raise ValueError("--raw is required for reporting")
    if args.mode == "verify":
        verify_evidence(args.raw)
        print(f"verified raw-derived SLO and summary: {args.raw}")
        return 0
    if args.out is None:
        raise ValueError("--out is required for report output")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.mode == "freeze-slo":
        workload, runs = load_series(args.raw)
        path = args.out / "slo.json"
        if path.exists():
            raise FileExistsError(f"use a fresh SLO lock destination: {path}")
        contract.write_json(path, derive_slo(runs, workload))
        return 0
    if args.slo_lock is None:
        raise ValueError("--slo-lock is required for scoring")
    slo = contract.read_json(args.slo_lock)
    workload, runs = load_series(args.raw, slo)
    path = args.out / "summary.json"
    if path.exists():
        raise FileExistsError(f"use a fresh summary destination: {path}")
    contract.write_json(path, summarize_cohort(runs, workload, slo))
    return 0
