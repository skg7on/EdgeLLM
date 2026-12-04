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

"""Capture and verify the two matched MLX-LM references."""

import argparse
from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone
import gzip
import hashlib
from itertools import groupby
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
from threading import Event, Lock, Thread
import time

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from tools.bench import contract, workloads


@dataclass(frozen=True)
class TokenResult:
    request_id: str
    token_id: int
    finish_reason: str | None = None


class RealClock:
    monotonic_ns = staticmethod(time.monotonic_ns)

    def wait_until(self, deadline, stop):
        while not stop.is_set():
            remaining = deadline - self.monotonic_ns()
            if remaining <= 0:
                return True
            stop.wait(remaining / 1e9)
        return False


class EventSink:
    def __init__(self, clock):
        self.clock = clock
        self.origin = None
        self.lock = Lock()
        self.records = []

    def emit(self, event, **fields):
        with self.lock:
            now = self.clock.monotonic_ns()
            if self.origin is None:
                self.origin = now
            self.records.append(dict(schema=1, seq=len(self.records), t_ns=now - self.origin,
                                     event=event, **fields))

    def emit_tokens(self, tokens):
        with self.lock:
            now = self.clock.monotonic_ns() - self.origin
            for request_id, ordinal in tokens:
                self.records.append(dict(schema=1, seq=len(self.records), t_ns=now,
                                         event="token", id=request_id, ordinal=ordinal))


@dataclass
class Active:
    quota: int
    reservation: int
    tokens: int
    output_hash: object

    @classmethod
    def start(cls, row, reservation):
        return cls(row["max_tokens"], reservation, 0, hashlib.sha256())

    @property
    def output_sha256(self):
        return "sha256:" + self.output_hash.hexdigest()

    def accept(self, token):
        self.output_hash.update(token.to_bytes(4, "little"))
        self.tokens += 1


def _arrivals(requests, clock, sink, ready, stop):
    try:
        for offset, rows in groupby(requests, key=lambda row: row["scheduled_ns"]):
            if not clock.wait_until(sink.origin + offset, stop):
                return
            burst = list(rows)
            for row in burst:
                sink.emit("arrival", **row)
            ready.put(burst)
    except Exception as error:
        ready.put(error)
    finally:
        ready.put(None)


def replay(workload: dict, fixture: dict, adapter, clock, sink: EventSink) -> dict:
    """Run a clocked producer and one device owner; record all arrivals through drain."""
    requests = workload["requests"]
    contract.validate_requests(requests)
    if fixture.keys() != {row["id"] for row in requests}:
        raise ValueError("fixture and arrival IDs differ")
    ready = Queue()
    stop = Event()
    pending = deque()
    active = {}
    ended = False
    reserved = 0
    cap = workload["cap_bytes"]
    peak_reserved = 0
    jointly_emitting_steps = 0
    max_active = 0

    def terminal(request_id, state, disposition, reason):
        sink.emit("terminal", id=request_id, disposition=disposition, reason=reason,
                  emitted=state.tokens, output_sha256=state.output_sha256)

    def consume(message):
        nonlocal ended
        if isinstance(message, Exception):
            raise message
        if message is None:
            ended = True
        else:
            pending.extend(message)

    sink.emit("replay_start")
    producer = Thread(target=_arrivals, args=(requests, clock, sink, ready, stop),
                      name="benchmark-arrivals", daemon=True)
    producer.start()
    try:
        while not ended or pending or active:
            if not pending and not active and not ended:
                try:
                    consume(ready.get(timeout=120 + requests[-1]["scheduled_ns"] / 1e9))
                except Empty as error:
                    raise TimeoutError("arrival producer did not supply the declared trace") from error
            while not ended:
                try:
                    consume(ready.get_nowait())
                except Empty:
                    break

            while pending and len(active) < workload["batch"]:
                row = pending.popleft()
                request_id = row["id"]
                prompt = fixture[request_id]
                reservation = (len(prompt) + row["max_tokens"]) * workload["kv_bytes_per_token"]
                state = Active.start(row, reservation)
                if cap is not None and reserved + reservation > cap:
                    terminal(request_id, state, "rejected", "resource_exhausted")
                    continue
                sink.emit("admitted", id=request_id)
                active[request_id] = state
                reserved += reservation
                peak_reserved = max(peak_reserved, reserved)
                max_active = max(max_active, len(active))
                offset = row["cache"]["offset"]
                adapter.submit(request_id, prompt[offset:], state.quota, row["cache"] if offset else None)

            if not active:
                continue

            tokens = adapter.step()
            if not tokens:
                raise RuntimeError("upstream returned no progress for active requests")
            sink.emit_tokens((token.request_id, active[token.request_id].tokens + 1) for token in tokens)
            step_ids = set()
            finished = []
            for token in tokens:
                request_id = token.request_id
                state = active.get(request_id)
                if state is None or request_id in step_ids:
                    raise ValueError(f"{request_id}: unexpected upstream response")
                step_ids.add(request_id)
                if state.tokens >= state.quota:
                    raise ValueError(f"{request_id}: upstream exceeded output quota")
                state.accept(token.token_id)
                if token.finish_reason == "length" and state.tokens == state.quota:
                    terminal(request_id, state, "completed", "length")
                    finished.append(request_id)
                elif token.finish_reason is not None:
                    disposition = "short" if state.tokens < state.quota else "error"
                    terminal(request_id, state, disposition, token.finish_reason)
                    finished.append(request_id)
                elif state.tokens == state.quota:
                    terminal(request_id, state, "error", "missing_length_finish")
                    finished.append(request_id)

            jointly_emitting_steps += len(step_ids) > 1
            adapter.finish_step()
            if finished and cap is not None:
                adapter.fence()
            for request_id in finished:
                reserved -= active.pop(request_id).reservation
                sink.emit("released", id=request_id)

        adapter.fence()
        adapter.close()
        sink.emit("replay_end", dropped=0)
    except Exception:
        for request_id, state in active.items():
            if not any(row.get("id") == request_id and row["event"] == "terminal" for row in sink.records):
                terminal(request_id, state, "error", "capture_aborted")
        try:
            adapter.fence()
        finally:
            adapter.close()
        raise
    finally:
        stop.set()
        producer.join(timeout=2)
    return {"max_active": max_active, "jointly_emitting_steps": jointly_emitting_steps,
            "peak_reserved_kv_bytes": peak_reserved}


def _write_journal(path, records):
    with path.open("xb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0, compresslevel=3) as stream:
            for record in records:
                stream.write((contract.canonical_json(record) + "\n").encode("utf-8"))


def record_replay(target, workload, fixture, adapter, clock, sampler=None):
    if target.exists():
        raise FileExistsError(f"use a fresh replay destination: {target}")
    sink = EventSink(clock)
    try:
        with sampler if sampler is not None else nullcontext():
            observations = replay(workload, fixture, adapter, clock, sink)
        contract.validate_replay(sink.records, workload)
    except Exception:
        incomplete = target.with_name(target.name.replace(".jsonl.gz", ".incomplete.jsonl.gz"))
        _write_journal(incomplete, sink.records)
        raise
    staging = target.with_name(target.name + ".partial")
    _write_journal(staging, sink.records)
    staging.rename(target)
    return observations


def _paths(args):
    profile = workloads.load_profile(args.profile)
    lock_path = args.model_lock or ROOT / profile["model_lock"]
    wheel_lock = args.env_lock or ROOT / profile["environment_lock"]
    lock = contract.read_json(lock_path)
    if args.model_lock:
        expected = contract.read_json(ROOT / profile["model_lock"])
        contract.assert_matched(workloads.model_identity(expected), workloads.model_identity(lock))
    model_root = args.model_root
    if not model_root:
        git_dir = subprocess.check_output(
            ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
            cwd=ROOT, text=True,
        ).strip()
        model_root = (Path(git_dir).parent / ".cache/m0.03-models/Qwen2.5-1.5B-Instruct-4bit"
                      / lock["revision"]["resolved_commit"])
    return profile, lock_path, lock, wheel_lock, model_root


def _run_phase(directory, name, workload, fixture, runtime, preseed):
    path = directory / f"{name}.jsonl.gz"
    adapter = runtime.adapter(workload, preseed)
    sampler = runtime.footprint_sampler()
    runtime.mx.reset_peak_memory()
    observations = record_replay(
        path, workload, {row["id"]: fixture[row["id"]] for row in workload["requests"]},
        adapter, RealClock(), sampler,
    )
    observations.update(runtime.memory(sampler))
    observations.update(adapter.observations())
    observations["events"] = path.name
    observations["event_sha256"] = contract.file_digest(path)
    return observations


def _worker(args):
    from tools.bench.mlx_lm_reference import Runtime

    started = datetime.now(timezone.utc).isoformat()
    profile, _, model_lock, wheel_lock, model_root = _paths(args)
    workloads.verify_snapshot(model_root, model_lock)
    runtime = Runtime(wheel_lock, model_lock, model_root)
    pool = workloads.token_pool(runtime.tokenizer, (ROOT / profile["corpus"]).read_text(encoding="utf-8"),
                                model_lock)
    workload, fixture = workloads.build_workload(profile, args.cohort, model_lock, pool)
    workloads.validate_fixture(workload, fixture)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    contract.write_json(out / "workload.json", workload)
    contract.write_json(out / "token-pool.json", pool)
    contract.write_json(out / "profile.json", profile)

    if args.mode == "preflight":
        contract.write_json(out / "preflight.json", runtime.preflight(workload, fixture))
        return

    first = _run_phase(out, "first_execution", workloads.phase_workload(workload), fixture, runtime, None)
    seed_start = time.monotonic_ns()
    preseed = runtime.seed(workload, fixture)
    seed_ns = time.monotonic_ns() - seed_start if preseed is not None else 0
    warmup = _run_phase(out, "warmup", workloads.phase_workload(workload, warmup=True), fixture, runtime, preseed)
    measured = _run_phase(out, "measured", workload, fixture, runtime, preseed)
    score = contract.summarize_replay(contract.load_jsonl(out / measured["events"]), workload, None)
    status = "PASS"
    reason = None
    if score["short"] or score["cancelled"] or score["error"]:
        status, reason = "FAIL", "unexpected terminal disposition under the fixed-output policy"
    if workload["adapter"] == "batch" and not workload["cap_bytes"] and not measured["jointly_emitting_steps"]:
        status, reason = "FAIL", "no jointly emitted tokens in the concurrent capture"

    metadata = runtime.environment()
    metadata["source_sha256"] = {
        str(path.relative_to(ROOT)): contract.file_digest(path)
        for path in sorted((ROOT / "tools/bench").glob("*.py"))
        if path.name != "reporting.py"
    }
    metadata["profile_sha256"] = contract.file_digest(args.profile)
    contract.write_json(out / "environment.json", metadata)
    receipt = {
        "schema": 1, "kind": "receipt", "run_id": args.run_id, "phase": "measured",
        "workload_sha256": workload["workload_sha256"], "adapter": workload["adapter"],
        "status": status, "reason": reason, "device": metadata["device"],
        "boundary": "local-token-api-arrival-through-device-drain", "started_utc": started,
        "environment_sha256": contract.file_digest(out / "environment.json"),
        "cold_load_ns": runtime.load_ns, "seed_ns": seed_ns, "first_execution": first, "warmup": warmup,
        **measured,
    }
    contract.write_json(out / "receipt.json", receipt)
    if status != "PASS":
        raise ValueError(reason)


def _child_command(args, mode, cohort, out):
    command = [sys.executable, str(Path(__file__).resolve()), "--mode", mode,
               "--profile", str(args.profile.resolve()), "--cohort", cohort, "--out", str(out.resolve())]
    for name in ("model_root", "model_lock", "env_lock"):
        path = getattr(args, name)
        if path:
            command.extend(["--" + name.replace("_", "-"), str(path.resolve())])
    return command


def _child_environment():
    return {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}


def capture(args):
    profile, _, _, _, _ = _paths(args)
    selected = [row for row in profile["cohorts"] if args.cohort in (None, row["id"])]
    if not selected:
        raise ValueError(f"unknown cohort: {args.cohort}")
    args.out.mkdir(parents=True, exist_ok=False)
    results = []
    for cohort in selected:
        root = args.out / cohort["id"]
        root.mkdir()
        preflight_command = _child_command(args, "preflight", cohort["id"], root / "preflight")
        with (root / "preflight.log").open("xb") as log:
            try:
                checked = subprocess.run(preflight_command, env=_child_environment(), stdout=log,
                                         stderr=subprocess.STDOUT, timeout=300)
                preflight_code = checked.returncode
            except subprocess.TimeoutExpired:
                log.write(b"preflight timed out\n")
                preflight_code = 1
        if preflight_code:
            status = "NOT_RUN" if preflight_code == 77 else "FAIL"
            results.append({"cohort": cohort["id"], "status": status, "reason": "see preflight.log"})
            contract.write_json(args.out / "capture-status.json", results)
            print(f"{cohort['id']}: {status} preflight (see {root / 'preflight.log'})", flush=True)
            continue
        workload = contract.read_json(root / "preflight/workload.json")
        failures = []
        for rep in range(1, workload["repetitions"] + 1):
            run_id = f"r{rep:02d}"
            command = _child_command(args, "worker", cohort["id"], root / run_id) + ["--run-id", run_id]
            with (root / f"{run_id}.log").open("xb") as log:
                try:
                    result = subprocess.run(command, env=_child_environment(), stdout=log,
                                            stderr=subprocess.STDOUT, timeout=600)
                    if not result.returncode:
                        actual = contract.read_json(root / run_id / "workload.json")
                        contract.assert_matched(workload, actual)
                        print(f"{cohort['id']} {run_id}: PASS", flush=True)
                        continue
                except subprocess.TimeoutExpired:
                    log.write(b"worker timed out\n")
            failures.append(run_id)
            print(f"{cohort['id']} {run_id}: FAIL (see worker log)", flush=True)
        results.append({"cohort": cohort["id"], "status": "FAIL" if failures else "PASS",
                        "failed_runs": failures})
        contract.write_json(args.out / "capture-status.json", results)
    return 1 if any(result["status"] == "FAIL" for result in results) else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("capture", "preflight", "worker", "freeze-slo", "summarize", "verify"),
                        default="capture")
    for flag in ("profile", "out", "raw", "slo-lock", "model-root", "model-lock", "env-lock"):
        parser.add_argument("--" + flag, type=Path)
    parser.add_argument("--cohort")
    parser.add_argument("--run-id")
    args = parser.parse_args(argv)
    try:
        if args.mode in ("freeze-slo", "summarize", "verify"):
            from tools.bench.reporting import report
            return report(args)
        if not args.profile or not args.out:
            parser.error("--profile and --out are required for capture")
        if args.mode == "capture":
            return capture(args)
        if not args.cohort:
            parser.error("--cohort is required for preflight and worker")
        if args.mode == "worker" and not args.run_id:
            parser.error("--run-id is required for worker")
        _worker(args)
        return 0
    except (FileNotFoundError, ModuleNotFoundError) as error:
        print(f"NOT_RUN: {error}", file=sys.stderr)
        return 77
    except (OSError, RuntimeError, ValueError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
