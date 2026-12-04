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

"""Portable M0.04 benchmark contract."""

import argparse
from copy import deepcopy
from pathlib import Path
import sys
from threading import Condition, Event
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
DIGEST = "sha256:" + "0" * 64
SLO = {"ttft_ns": 400_000_000, "p95_itl_ns": 200_000_000}
REQUESTS = [
    {"id": request_id, "scheduled_ns": offset, "max_tokens": 3,
     "prompt_sha256": DIGEST, "cache": {"kind": "empty", "offset": 0}}
    for request_id, offset in zip("ABCD", (0, 500_000_000, 1_200_000_000, 2_500_000_000))
]


class BenchmarkContract(unittest.TestCase):
    def setUp(self):
        try:
            from tools.bench import contract
        except ModuleNotFoundError as error:
            self.fail(f"benchmark contract unavailable: {error}")
        self.contract = contract
        self.workload = {"requests": deepcopy(REQUESTS)}
        self.events = contract.load_jsonl(
            ROOT / "tests/perf/fixtures/m0-04-four-seconds.jsonl"
        )

    def test_four_second_replay(self):
        self.contract.validate_replay(self.events, self.workload)
        result = self.contract.summarize_replay(self.events, self.workload, SLO)
        expected = dict(arrivals=4, completed=3, rejected=1, cancelled=0,
                        qualifying=2, slo_misses=1, wall_ns=4_000_000_000, goodput_rps=0.5)
        self.assertEqual({key: result[key] for key in expected}, expected)
        self.assertEqual(result["requests"]["B"]["ttft_ns"], SLO["ttft_ns"])
        self.assertTrue(result["requests"]["B"]["qualifies"])
        self.assertFalse(result["requests"]["C"]["qualifies"])

    def test_final_drain_counts_after_last_emit(self):
        self.events[-1]["t_ns"] = 5_000_000_000
        result = self.contract.summarize_replay(self.events, self.workload, SLO)
        self.assertEqual(result["goodput_rps"], 0.4)

    def test_nearest_rank(self):
        self.assertEqual(self.contract.nearest_rank(range(1, 21), 95), 19)
        self.assertIsNone(self.contract.nearest_rank([], 95))

    def test_trace_lifecycle_and_clock(self):
        for index, field, value, message in [
            (2, "t_ns", -1, "time"),
            (4, "seq", 5, "sequence"),
            (7, "id", "A", "arrival"),
            (4, "ordinal", 3, "ordinal"),
            (-1, "dropped", 1, "dropped"),
            (-1, "t_ns", 3_000_000_000, "time"),
        ]:
            with self.subTest(index=index, field=field):
                events = deepcopy(self.events)
                events[index][field] = value
                with self.assertRaisesRegex(ValueError, message):
                    self.contract.validate_replay(events, self.workload)

    def test_early_eos_and_cancel_never_qualify(self):
        for disposition, reason in [("short", "eos"), ("cancelled", "cancelled")]:
            with self.subTest(disposition=disposition):
                events = [
                    event for event in deepcopy(self.events)
                    if not (event.get("id") == "B" and event.get("ordinal", 0) > 1)
                ]
                for seq, event in enumerate(events):
                    event["seq"] = seq
                    if event.get("id") == "B" and event["event"] == "terminal":
                        event.update(disposition=disposition, reason=reason, emitted=1)
                result = self.contract.summarize_replay(events, self.workload, SLO)
                self.assertEqual(result["arrivals"], 4)
                self.assertEqual(result["qualifying"], 1)
                self.assertEqual(result[disposition], 1)
                self.assertIsNone(result["requests"]["B"]["tpot_ns"])
                self.assertIsNone(result["requests"]["B"]["p95_itl_ns"])

    def test_comparison_rejects_identity_mutations(self):
        ref = dict(workload=dict(input_sha256=DIGEST, max_tokens=3, eos_policy="fixed",
                                 sampler=dict(seed=1), kv_dtype="float16", cache="empty",
                                 trace_sha256=DIGEST, cap_bytes=None),
                   slo_sha256=DIGEST, device=dict(name="test", power="AC"), boundary="api")
        for path, value in [
            (("workload", "input_sha256"), "changed"),
            (("workload", "max_tokens"), 4),
            (("workload", "cache"), "warm"),
            (("workload", "eos_policy"), "stop"),
            (("workload", "sampler", "seed"), 2),
            (("workload", "kv_dtype"), "bfloat16"),
            (("workload", "trace_sha256"), "changed"),
            (("workload", "cap_bytes"), 1),
            (("slo_sha256",), "changed"),
            (("device", "power"), "battery"),
        ]:
            with self.subTest(path=path):
                candidate = deepcopy(ref)
                target = candidate
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] = value
                with self.assertRaisesRegex(ValueError, path[-1]):
                    self.contract.assert_matched(ref, candidate)
        self.assertEqual(self.contract.digest(ref), self.contract.digest(dict(reversed(list(ref.items())))))

    def test_locked_profile_matrix(self):
        from tools.bench.workloads import build_workload, load_profile

        model = self.contract.read_json(ROOT / "fixtures/manifests/qwen2.5-1.5b-instruct.json")
        pool = list(range(100, 500))
        cases = {
            "interactive": ("p2048-o256", 1, 2048, 256),
            "mixed": ("b2", 200, 512, 128),
            "prefix": ("b4-seeded", 200, 2048, 256),
            "pressure": ("b2-capped", 40, 7936, 256),
        }
        for name, (cohort, arrivals, prompt, quota) in cases.items():
            with self.subTest(profile=name):
                profile = load_profile(ROOT / f"configs/bench/{name}.json")
                lock, fixture = build_workload(profile, cohort, model, pool)
                self.assertEqual(len(fixture), arrivals)
                self.assertEqual(len(fixture["r0000"]), prompt)
                self.assertEqual(lock["requests"][0]["max_tokens"], quota)
                self.assertEqual(len({row["id"] for row in lock["requests"]}), arrivals)
                if name == "prefix":
                    self.assertEqual({tuple(tokens[:1536]) for tokens in fixture.values()},
                                     {tuple(fixture["r0000"][:1536])})
                    self.assertEqual(len({tuple(tokens[1536:]) for tokens in fixture.values()}), arrivals)

    def test_fixture_digest_covers_ordered_ids(self):
        from tools.bench import workloads

        model = self.contract.read_json(ROOT / "fixtures/manifests/qwen2.5-1.5b-instruct.json")
        profile = workloads.load_profile(ROOT / "configs/bench/interactive.json")
        pool = list(range(100, 500))
        lock, fixture = workloads.build_workload(profile, "p512-o128", model, pool)
        self.assertEqual(workloads.build_workload(profile, "p512-o128", model, pool), (lock, fixture))
        prompt = fixture["r0000"]
        index = next(i for i, token in enumerate(prompt) if token != prompt[0])
        prompt[0], prompt[index] = prompt[index], prompt[0]
        with self.assertRaisesRegex(ValueError, "r0000"):
            workloads.validate_fixture(lock, fixture)
        profile["cohorts"][0]["context"] = 639
        with self.assertRaisesRegex(ValueError, "context"):
            workloads.build_workload(profile, "p512-o128", model, pool)

    def test_unverified_snapshot_cannot_start_real_capture(self):
        from tools.bench.workloads import verify_snapshot
        from tempfile import TemporaryDirectory

        lock = self.contract.read_json(ROOT / "fixtures/manifests/qwen2.5-1.5b-instruct.json")
        with TemporaryDirectory() as directory:
            damaged = deepcopy(lock)
            damaged["digests"]["tokenizer_sha256"] = None
            with self.assertRaisesRegex(ValueError, "tokenizer_sha256"):
                verify_snapshot(Path(directory), damaged)
            with self.assertRaisesRegex(ValueError, "missing|snapshot"):
                verify_snapshot(Path(directory), lock)

    def test_arrivals_continue_during_device_step(self):
        from tools.bench.run_reference import EventSink, TokenResult, replay

        arrived = Event()

        class Clock:
            now = 0
            condition = Condition()

            def monotonic_ns(self):
                return self.now

            def wait_until(self, deadline, stop):
                with self.condition:
                    self.condition.wait_for(lambda: self.now >= deadline or stop.is_set(), 2)
                return not stop.is_set() and self.now >= deadline

            def advance(self, now):
                with self.condition:
                    self.now = now
                    self.condition.notify_all()

        class Sink(EventSink):
            def emit(self, event, **fields):
                super().emit(event, **fields)
                if event == "arrival" and fields["id"] == "B":
                    arrived.set()

        class Adapter:
            active = []
            steps = 0

            def submit(self, request_id, tokens, max_tokens, initial_cache):
                self.active.append(request_id)

            def step(self):
                self.steps += 1
                if self.steps == 1:
                    clock.advance(20_000_000)
                    if not arrived.wait(2):
                        raise AssertionError("arrival was blocked by the device step")
                    clock.advance(100_000_000)
                active, self.active = self.active, []
                return [TokenResult(request_id, 24, "length") for request_id in active]

            def fence(self):
                clock.advance(clock.now + 1)

            def finish_step(self):
                pass

            def close(self):
                pass

        clock = Clock()
        sink = Sink(clock)
        requests = deepcopy(REQUESTS[:2])
        requests[0]["max_tokens"] = requests[1]["max_tokens"] = 1
        requests[1]["scheduled_ns"] = 20_000_000
        workload = {"requests": requests, "batch": 2, "cap_bytes": None,
                    "kv_bytes_per_token": 1}
        replay(workload, {"A": [1], "B": [2]}, Adapter(), clock, sink)
        result = self.contract.summarize_replay(sink.records, workload, None)
        self.assertEqual(result["requests"]["B"]["admission_delay_ns"], 80_000_000)
        self.assertEqual(result["requests"]["B"]["ttft_ns"], 80_000_000)

    def test_incomplete_capture_cannot_publish_summary(self):
        from tempfile import TemporaryDirectory
        from tools.bench.run_reference import EventSink, RealClock, record_replay

        class FailingAdapter:
            def submit(self, *args):
                raise RuntimeError("synthetic upstream error")

            def fence(self):
                pass

            def close(self):
                pass

        workload = {"requests": REQUESTS[:1], "batch": 1, "cap_bytes": None,
                    "kv_bytes_per_token": 1}
        with TemporaryDirectory() as directory:
            target = Path(directory) / "raw.jsonl.gz"
            with self.assertRaisesRegex(RuntimeError, "synthetic upstream error"):
                record_replay(target, workload, {"A": [1]}, FailingAdapter(), RealClock())
            self.assertFalse(target.exists())
            self.assertTrue(target.with_name("raw.incomplete.jsonl.gz").is_file())
            target.touch()
            with self.assertRaises(FileExistsError):
                record_replay(target, workload, {"A": [1]}, FailingAdapter(), RealClock())

    def test_freeze_requires_equivalent_repetitions(self):
        from tools.bench.reporting import derive_slo

        metrics = self.contract.summarize_replay(self.events, self.workload, None)
        for adapter, count in (("batch", 5), ("single", 10)):
            workload = dict(cohort="synthetic", adapter=adapter, repetitions=count, workload_sha256=DIGEST)
            runs = [
                {"receipt": dict(schema=1, kind="receipt", run_id=f"r{i}", phase="measured",
                                 workload_sha256=DIGEST, adapter=adapter, status="PASS",
                                 device={"name": "synthetic"}, boundary="simulated",
                                 capture_identity={"oracle": "fixture"}),
                 "metrics": metrics, "receipt_sha256": self.contract.digest(i)}
                for i in range(count)
            ]
            lock = derive_slo(runs, workload)
            self.assertEqual(lock["ttft_ns"], 400_000_000)
            self.assertEqual(lock["p95_itl_ns"], 2_300_000_000)
            self.assertEqual(lock["samples"], count * 3)
            for bad_runs in (runs[:-1], runs[:-1] + [runs[0]]):
                with self.assertRaises(ValueError):
                    derive_slo(bad_runs, workload)
            for key, bad in (("phase", "warmup"), ("adapter", "different"),
                             ("workload_sha256", "different"), ("status", "FAIL")):
                bad_runs = deepcopy(runs)
                bad_runs[-1]["receipt"][key] = bad
                with self.assertRaisesRegex(ValueError, key):
                    derive_slo(bad_runs, workload)
            with self.assertRaisesRegex(ValueError, "synthetic"):
                derive_slo(runs, dict(workload, cohort="production"))

    def test_raw_recompute_detects_summary_drift(self):
        from tools.bench.reporting import verify_evidence
        from tools.bench.run_reference import _write_journal
        from tools.bench.workloads import build_workload, load_profile
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "r01"
            run.mkdir()
            events = run / "measured.jsonl.gz"
            _write_journal(events, self.events)
            model = self.contract.read_json(ROOT / "fixtures/manifests/qwen2.5-1.5b-instruct.json")
            profile = load_profile(ROOT / "configs/bench/interactive.json")
            workload, _ = build_workload(profile, "p512-o128", model, list(range(100, 500)))
            self.contract.write_json(root / "workload.json", workload)
            self.contract.write_json(run / "receipt.json", {
                "schema": 1, "kind": "receipt", "run_id": "r01", "phase": "measured",
                "workload_sha256": workload["workload_sha256"], "adapter": "single",
                "status": "PASS", "events": events.name, "event_sha256": self.contract.file_digest(events),
            })
            with events.open("ab") as stream:
                stream.write(b"changed")
            with self.assertRaisesRegex(ValueError, "event_sha256"):
                verify_evidence(root)

    def test_match_device_power_ignores_ephemeral_sleep_assertions(self):
        from tools.bench.reporting import comparable_device

        device = {"name": "Apple M5", "power": "Now drawing from 'AC Power'",
                  "power_settings": "sleep 0 (sleep prevented by sharingd)\nlowpowermode 0\n"}
        other = dict(device, power_settings="sleep 0 (sleep prevented by powerd)\nlowpowermode 0\n")
        self.assertEqual(comparable_device(device), comparable_device(other))
        other["power_settings"] = "sleep 0 (sleep prevented by powerd)\nlowpowermode 1\n"
        self.assertNotEqual(comparable_device(device), comparable_device(other))

    def test_comparison_validates_types_inside_ordered_arrays(self):
        with self.assertRaisesRegex(ValueError, "ids"):
            self.contract.assert_matched({"ids": [0, 1]}, {"ids": [False, True]})

    def test_real_admission_policy_rejects_uncapped_rejection(self):
        workload = dict(self.workload, batch=2, cap_bytes=None, kv_bytes_per_token=1,
                        prompt_lengths={row["id"]: 1 for row in REQUESTS})
        with self.assertRaisesRegex(ValueError, "uncapped.*rejection"):
            self.contract.summarize_replay(self.events, workload, None)

    def test_batch_token_events_share_the_publication_time(self):
        from tools.bench.run_reference import EventSink

        class Clock:
            now = 0

            def monotonic_ns(self):
                self.now += 1
                return self.now

        sink = EventSink(Clock())
        sink.emit("replay_start")
        sink.emit_tokens([("A", 1), ("B", 3)])
        self.assertEqual([(record["seq"], record["t_ns"]) for record in sink.records],
                         [(0, 0), (1, 1), (2, 1)])

    def test_equal_offset_arrivals_keep_the_locked_order(self):
        self.workload["requests"][1]["scheduled_ns"] = 0
        self.workload["requests"][0], self.workload["requests"][1] = (
            self.workload["requests"][1], self.workload["requests"][0]
        )
        for event in self.events:
            if event["event"] == "arrival" and event["id"] == "B":
                event["scheduled_ns"] = 0
        with self.assertRaisesRegex(ValueError, "arrival order"):
            self.contract.validate_replay(self.events, self.workload)

    def test_joint_decode_requires_distinct_requests(self):
        events = [deepcopy(event) for event in self.events if event.get("id") in (None, "A")]
        events.insert(-1, dict(schema=1, event="released", id="A", t_ns=400_000_000))
        token_times = [event for event in events if event["event"] == "token"]
        token_times[1]["t_ns"] = token_times[0]["t_ns"]
        for seq, event in enumerate(events):
            event["seq"] = seq
        workload = {"requests": self.workload["requests"][:1], "batch": 1, "cap_bytes": None,
                    "prompt_lengths": {"A": 1}, "kv_bytes_per_token": 1}
        result = self.contract.summarize_replay(events, workload, SLO)
        self.assertEqual(result["capacity"]["jointly_emitting_steps"], 0)

    def test_model_lock_override_must_match_the_profile(self):
        from tempfile import TemporaryDirectory
        from tools.bench.run_reference import _paths

        model = self.contract.read_json(ROOT / "fixtures/manifests/qwen2.5-1.5b-instruct.json")
        with TemporaryDirectory() as directory:
            local = Path(directory)
            override = local / "model.json"
            args = argparse.Namespace(profile=ROOT / "configs/bench/interactive.json",
                                      model_lock=override, model_root=local, env_lock=None)
            self.contract.write_json(override, model)
            self.assertEqual(_paths(args)[2]["digests"], model["digests"])
            model["revision"]["resolved_commit"] = "f" * 40
            self.contract.write_json(override, model)
            with self.assertRaisesRegex(ValueError, "revision"):
                _paths(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--repo-root", type=Path, default=ROOT)
    args, rest = parser.parse_known_args()
    if args.repo_root.resolve() != ROOT:
        parser.error("--repo-root must identify the checkout containing this test")
    unittest.main(argv=[sys.argv[0], *rest], verbosity=2)
