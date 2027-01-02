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

"""T-M2-05.evidence: negative controls for ci/check-m205.py.

Builds one valid synthetic result directory and one valid synthetic manifest
repository, then verifies that each single-field corruption is rejected.
"""

import argparse
import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

PREDECESSORS = [
    "T-M2-01.lifecycle",
    "T-M2-01.queues",
    "T-M2-02.mock",
    "T-M2-03.commit",
    "T-M2-03.engine",
    "T-M2-03.plan",
    "T-M2-03.protocol",
    "T-M2-03.quarantine",
    "T-M2-03.submission",
    "T-M2-03.trace",
    "T-M2-04.budget",
    "T-M2-04.cycles",
    "T-M2-04.identity",
    "T-M2-04.load",
    "T-M2-04.pressure",
    "T-M2-04.report",
    "T-M2-04.transaction",
]

CASES = [
    "clock",
    "evidence",
    "faults",
    "invariants",
    "minimize",
    "qualification",
    "replay",
    "stress",
]


def base_summary(name):
    return {
        "schema": 1,
        "case": "T-M2-05." + name,
        "ok": True,
        "check_failures": 0,
    }


def valid_summaries():
    summaries = {}
    summaries["clock"] = {
        **base_summary("clock"),
        "cost_ns_2_4_1": 157,
        "tied_order_ok": True,
        "arrival_ids": [1, 2],
        "invalid_scripts_rejected": True,
        "fault_rules_tested": 3,
    }
    summaries["evidence"] = {
        **base_summary("evidence"),
        "mutations_checked": 23,
    }
    summaries["faults"] = {
        **base_summary("faults"),
        "replacement_peak_bytes": 2976,
        "cap_accepted_at": 2976,
        "cap_refused_at": 2975,
        "refused_release_retry": True,
        "partial_failure_refund": True,
        "fault_families": [
            "failed_prepare",
            "submit_no_work",
            "delayed_ready",
            "poll_timeout",
            "partial_write",
            "bad_processed_count",
            "bad_generation",
            "bad_epoch",
            "lost_event",
            "device_lost",
            "failed_teardown",
            "refused_close",
        ],
        "stale_after_reuse": {"ok": True, "successor_leases": 1},
        "two_sessions": {
            "a_fault_hits": 1,
            "b_fault_hits": 0,
            "binding_cleared_on_failed_open": True,
        },
    }
    summaries["invariants"] = {
        **base_summary("invariants"),
        "mutations_detected": 16,
        "illegal_reclaim": {
            "code": "reclaim_while_leased",
            "seq": 6,
            "allocation": 1,
            "valid_witness_clean": True,
        },
        "checker_negative_controls": {
            "wrong_proof_identity": True,
            "physical_peak_over_cap": True,
            "active_grants_at_final_drain": True,
            "rollback_after_accept_rejected": True,
            "teardown_wrong_device_rejected": True,
            "fence_request_generation_rejected": True,
            "oom_temporary_cleanup_accepted": True,
            "accepted_write_leased": True,
            "ledger_peak_over_cap_rejected": True,
            "ledger_peak_below_balances_rejected": True,
            "ledger_peak_regression_rejected": True,
        },
    }
    summaries["minimize"] = {
        **base_summary("minimize"),
        "reproduces": True,
        "predecessor_passes": True,
        "no_removable_action": True,
        "reduction_complete": True,
        "golden_vector_ok": True,
        "original_actions": 7,
        "minimized_actions": 4,
        "original_digest": "a" * 64,
        "minimized_digest": "b" * 64,
        "wrong_target_rejected": True,
        "dangling_injection_rejected": True,
        "failure_preservation": {
            "failure_preserved": True,
            "failure_fixture_exists": True,
            "pass1_trace_preserved": True,
            "pass2_trace_preserved": True,
            "episode_input_preserved": True,
            "differing_field": "time.tick",
            "minimized_reproduces": True,
            "minimized_complete": True,
            "fixture_round_trips": True,
            "transform_recipe_preserved": True,
            "minimized_fixture_round_trips": True,
            "cli_failure_replay_exit": 1,
            "cli_minimize_exit": 0,
            "cli_minimized_replay_exit": 1,
        },
        "later_failure_preservation": {
            "failure_preserved": True,
            "failure_fixture_exists": True,
            "failing_episode": 15,
            "fixture_episodes": 1,
            "fixture_actions": 2,
            "prefix_trimmed": True,
            "recipe_preserved": True,
            "fixture_round_trips": True,
            "passing_episode_files_pruned": True,
            "cli_failure_replay_exit": 1,
            "cli_minimize_exit": 0,
            "cli_minimized_replay_exit": 1,
        },
        "drain_failure": {
            "failure_preserved": True,
            "failure_code": "unsettled_grant",
            "failure_phase": "drain",
            "failed_episode_violations_counted": True,
            "failure_fixture_has_shutdown": True,
            "minimized_retains_shutdown": True,
            "minimized_keeps_drain_leak": True,
            "minimized_actions": 1,
            "cli_failure_replay_exit": 1,
            "cli_minimize_exit": 0,
            "cli_minimized_replay_exit": 1,
        },
        "invalid_fixtures": {
            "wrong_target_replay_exit_2": True,
            "wrong_target_minimize_exit_2": True,
            "profile_digest_changes_with_cost": True,
            "profile_mismatch_replay_exit_2": True,
            "profile_mismatch_minimize_exit_2": True,
        },
    }
    seed_coverage = {
        "submit": 1,
        "reserve": 1,
        "preempt": 1,
        "complete": 1,
        "fail": 1,
        "reclaim": 1,
        "cancel": 1,
        "stop": 1,
        "delayed_faults": 1,
        "reordered": 1,
        "stale": 1,
    }
    seeds = []
    for seed in (1801, 2003, 2004, 2005):
        seeds.append({
            "seed": seed,
            "executed_actions": 25000,
            "second_pass_actions": 25000,
            "attempts": 25151,
            "rejected": 1,
            "skipped": 100,
            "empty_polls": 50,
            "generated_events": 100,
            "episodes": 12,
            "input_digest": "c" * 64,
            "input_digest_second": "c" * 64,
            "trace_digest": "d" * 64,
            "trace_digest_second": "d" * 64,
            "inputs_equal": True,
            "traces_equal": True,
            "violations": 0,
            "dropped": 0,
            "ok": True,
            "coverage": dict(seed_coverage),
        })
    coverage = {bucket: count * len(seeds)
                for bucket, count in seed_coverage.items()}
    summaries["qualification"] = {
        **base_summary("qualification"),
        "generator_version": 1,
        "passes": 2,
        "distinct_actions": 100000,
        "qualifies": True,
        "attempts": 100604,
        "rejected": 4,
        "skipped": 400,
        "empty_polls": 200,
        "generated_events": 400,
        "seeds": seeds,
        "coverage": coverage,
    }
    summaries["replay"] = {
        **base_summary("replay"),
        "deadline_at_fence": {
            "expired_emitted": 0,
            "expired_terminals": 1,
            "expired_deadline": True,
            "rows_equal": True,
            "digest_a": "e" * 64,
            "digest_b": "e" * 64,
            "corrupted_seq": 12,
            "corrupted_field": "identity.epoch",
            "dropped": 0,
        },
        "pressure_frontier": {
            "preempt": True,
            "physical_close_between_emits": True,
            "first_output": {
                "prompt_len": 5,
                "history_len": 6,
                "committed_kv": 5,
                "emitted": 1,
                "position": 5,
            },
            "next_committed": 6,
            "next_emitted": 2,
            "output_matches_uninterrupted": True,
            "emitted_tokens_compared": 2,
            "early_reclaim_mutation": {
                "code": "reclaim_while_leased",
                "seq": 21,
                "allocation": 3,
            },
        },
        "fresh_replay": {
            "rows_equal": True,
            "digest_a": "f" * 64,
            "digest_b": "f" * 64,
            "rows_a": 100,
            "rows_b": 100,
            "dropped": 0,
        },
        "privacy": {
            "forbidden_fields_absent": True,
            "extra_property_rejected": True,
            "unknown_version_rejected": True,
            "truncated_record_rejected": True,
        },
        "readiness_identity": {
            "stale_ready_after_deadline_emitted": 0,
            "stale_ready_after_deadline_terminals": 1,
            "stale_ready_after_deadline_expired": True,
            "stale_ready_after_deadline_skipped": 1,
            "early_stale_ready_skipped": 1,
            "virtual_readiness_time_ns": 145,
            "virtual_cost_measured": True,
            "padding_attempts": 100000,
            "padding_executed": 2,
            "padding_skipped": 99998,
            "padding_does_not_qualify": True,
            "live_poll_attempts": 100001,
            "live_poll_executed": 1,
            "live_poll_empty": 100000,
            "live_poll_does_not_qualify": True,
        },
        "serialization": {
            "scenarios_checked": 5,
            "checker_results_identical": True,
            "reencoded_equal": True,
            "mutated_violation_preserved": True,
        },
        "fault_identity": {
            "mandatory_unknown_fault_rejected": True,
            "stable_binding_hits": 1,
            "stable_binding_target_nonmatching": True,
        },
        "sink_errors": {
            "failing_sink_rejected": True,
            "dropped_sink_reported": 3,
            "dropped_sink_failed_run": True,
        },
    }
    backends = []
    for backend in ("mock", "cpu_ref"):
        backends.append({
            "backend": backend,
            "rounds": 32,
            "accepted": 100,
            "rejected": 50,
            "detached": 10,
            "terminals_delivered": 90,
            "attached_expected_terminals": 90,
            "owner_terminals": 100,
            "missing_owner_terminals": 0,
            "duplicate_owner_terminals": 0,
            "unknown_terminals": 0,
            "post_close_rejections": 32,
            "post_close_accepts": 0,
            "post_close_wrong_status": 0,
            "in_progress_rejections": 32,
            "in_progress_accepts": 0,
            "in_progress_wrong_status": 0,
            "max_concurrent_submits": 2,
            "overlap_witnessed": 32,
            "timeout_confirmations": 32,
            "duplicate_reader_terminals": 0,
            "clean_drain": True,
            "repeated_positions": 0,
            "post_terminal_events": 0,
            "duplicate_terminals": 0,
            "handles_by_kind": [0, 0, 0, 0, 0, 0, 0],
            "live_bytes": 0,
            "double_releases": 0,
            "ok": True,
        })
    summaries["stress"] = {
        **base_summary("stress"),
        "rounds": 32,
        "owner_publications_independent": True,
        "serialized_control_overlap_rejected": True,
        "backends": backends,
        "shutdown_while_leased": {
            "timeout": True,
            "leases_retained": 1,
            "live_handles_after_drain": 0,
            "red_control_rejected": True,
        },
    }
    return summaries


def write_results(directory, preset="linux-arm64-asan"):
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, "inventory.json"), "w",
              encoding="utf-8") as handle:
        tests = [{"name": name} for name in PREDECESSORS]
        tests += [{"name": "T-M2-05." + case} for case in CASES]
        json.dump({"tests": tests}, handle)
    with open(os.path.join(directory, "tests.xml"), "w",
              encoding="utf-8") as handle:
        handle.write('<testsuite name="m205">\n')
        for case in CASES:
            handle.write(
                '  <testcase name="T-M2-05.%s" classname="m205"/>\n' % case)
        handle.write("</testsuite>\n")
    flags = "-fsanitize=address,undefined -fno-omit-frame-pointer"
    if "tsan" in preset:
        flags = "-fsanitize=thread -fno-omit-frame-pointer"
    elif "asan" not in preset:
        flags = "-O2"
    environment = {
        "schema": 1,
        "preset": preset,
        "architecture": "aarch64" if "linux-arm64" in preset else "arm64",
        "cxx_flags": flags,
        "build_type": "Debug",
    }
    with open(os.path.join(directory, "environment.json"), "w",
              encoding="utf-8") as handle:
        json.dump(environment, handle)
    with open(os.path.join(directory, "acceptance.log"), "w",
              encoding="utf-8") as handle:
        handle.write("100% tests passed, 0 tests failed out of 8\n")
    for name, document in valid_summaries().items():
        with open(os.path.join(directory, name + ".json"), "w",
                  encoding="utf-8") as handle:
            json.dump(document, handle)


class EvidenceValidatorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        parser = argparse.ArgumentParser()
        parser.add_argument("--repo-root", default=".")
        cls.args, _ = parser.parse_known_args()
        cls.validator = os.path.join(
            cls.args.repo_root, "ci", "check-m205.py")

    def run_validator(self, argv):
        return subprocess.run(
            [sys.executable, "-I", self.validator] + argv,
            capture_output=True, text=True)

    def test_valid_and_mutations(self):
        with tempfile.TemporaryDirectory() as root:
            valid = os.path.join(root, "valid")
            write_results(valid)
            good = self.run_validator([
                "--preset", "linux-arm64-asan", "--results", valid])
            self.assertEqual(good.returncode, 0, good.stderr)
            mutations = []
            mutations.append(("missing_case", self.mutate_missing_case))
            mutations.append(("duplicated_case", self.mutate_duplicate_case))
            mutations.append(("skipped_case", self.mutate_skipped_case))
            mutations.append(("below_floor", self.mutate_below_floor))
            mutations.append(("digest_mismatch", self.mutate_digest))
            mutations.append(
                ("absent_negative_control", self.mutate_negative_control))
            mutations.append(
                ("missing_stress_backend", self.mutate_stress_backend))
            mutations.append(
                ("sanitizer_diagnostic", self.mutate_sanitizer_log))
            mutations.append(
                ("wrong_architecture", self.mutate_architecture))
            mutations.append(
                ("padding_accounting", self.mutate_padding_accounting))
            mutations.append(
                ("missing_owner_publication",
                 self.mutate_missing_owner_publication))
            mutations.append(
                ("post_terminal_accept", self.mutate_post_close_accept))
            mutations.append(
                ("empty_poll_accounting",
                 self.mutate_empty_poll_accounting))
            mutations.append(
                ("serialization_equivalence",
                 self.mutate_serialization_equivalence))
            mutations.append(
                ("in_progress_closure_accept",
                 self.mutate_in_progress_closure_accept))
            mutations.append(
                ("serialized_overlap_control",
                 self.mutate_serialized_overlap_control))
            mutations.append(
                ("later_failure_prefix", self.mutate_later_failure_prefix))
            mutations.append(
                ("qualification_distinct_total",
                 self.mutate_qualification_distinct_total))
            mutations.append(
                ("qualification_coverage_total",
                 self.mutate_qualification_coverage_total))
            mutations.append(
                ("drain_failure_phase", self.mutate_drain_failure_phase))
            mutations.append(
                ("invalid_profile_digest_control",
                 self.mutate_invalid_profile_digest_control))
            for name, mutator in mutations:
                copy_dir = os.path.join(root, name)
                shutil.copytree(valid, copy_dir)
                mutator(copy_dir)
                result = self.run_validator([
                    "--preset", "linux-arm64-asan", "--results", copy_dir])
                self.assertNotEqual(
                    result.returncode, 0,
                    "mutation %s was accepted" % name)

    @staticmethod
    def load(directory, name):
        with open(os.path.join(directory, name), "r",
                  encoding="utf-8") as handle:
            return json.load(handle)

    @staticmethod
    def store(directory, name, document):
        with open(os.path.join(directory, name), "w",
                  encoding="utf-8") as handle:
            json.dump(document, handle)

    def mutate_missing_case(self, directory):
        inventory = self.load(directory, "inventory.json")
        inventory["tests"] = [
            entry for entry in inventory["tests"]
            if entry["name"] != "T-M2-05.clock"
        ]
        self.store(directory, "inventory.json", inventory)

    def mutate_duplicate_case(self, directory):
        text_path = os.path.join(directory, "tests.xml")
        with open(text_path, "r", encoding="utf-8") as handle:
            text = handle.read()
        text = text.replace(
            "</testsuite>",
            '  <testcase name="T-M2-05.clock" classname="m205"/>\n'
            "</testsuite>")
        with open(text_path, "w", encoding="utf-8") as handle:
            handle.write(text)

    def mutate_skipped_case(self, directory):
        text_path = os.path.join(directory, "tests.xml")
        with open(text_path, "r", encoding="utf-8") as handle:
            text = handle.read()
        text = text.replace(
            '<testcase name="T-M2-05.clock" classname="m205"/>',
            '<testcase name="T-M2-05.clock" classname="m205">'
            "<skipped/></testcase>")
        with open(text_path, "w", encoding="utf-8") as handle:
            handle.write(text)

    def mutate_below_floor(self, directory):
        document = self.load(directory, "qualification.json")
        document["distinct_actions"] = 99999
        self.store(directory, "qualification.json", document)

    def mutate_digest(self, directory):
        document = self.load(directory, "qualification.json")
        document["seeds"][0]["trace_digest_second"] = "0" * 64
        self.store(directory, "qualification.json", document)

    def mutate_negative_control(self, directory):
        document = self.load(directory, "replay.json")
        del document["pressure_frontier"]["early_reclaim_mutation"]
        self.store(directory, "replay.json", document)

    def mutate_stress_backend(self, directory):
        document = self.load(directory, "stress.json")
        document["backends"] = [
            entry for entry in document["backends"]
            if entry["backend"] != "cpu_ref"
        ]
        self.store(directory, "stress.json", document)

    def mutate_sanitizer_log(self, directory):
        path = os.path.join(directory, "acceptance.log")
        with open(path, "a", encoding="utf-8") as handle:
            handle.write("==ERROR: AddressSanitizer: heap-use-after-free\n")

    def mutate_architecture(self, directory):
        document = self.load(directory, "environment.json")
        document["architecture"] = "x86_64"
        self.store(directory, "environment.json", document)

    def mutate_padding_accounting(self, directory):
        document = self.load(directory, "qualification.json")
        document["seeds"][0]["attempts"] = 99999
        self.store(directory, "qualification.json", document)

    def mutate_missing_owner_publication(self, directory):
        document = self.load(directory, "stress.json")
        document["backends"][0]["missing_owner_terminals"] = 1
        self.store(directory, "stress.json", document)

    def mutate_post_close_accept(self, directory):
        document = self.load(directory, "stress.json")
        document["backends"][0]["post_close_accepts"] = 1
        self.store(directory, "stress.json", document)

    def mutate_empty_poll_accounting(self, directory):
        document = self.load(directory, "qualification.json")
        document["seeds"][0]["empty_polls"] = 49
        self.store(directory, "qualification.json", document)

    def mutate_serialization_equivalence(self, directory):
        document = self.load(directory, "replay.json")
        document["serialization"]["checker_results_identical"] = False
        self.store(directory, "replay.json", document)

    def mutate_in_progress_closure_accept(self, directory):
        document = self.load(directory, "stress.json")
        document["backends"][0]["in_progress_accepts"] = 1
        self.store(directory, "stress.json", document)

    def mutate_serialized_overlap_control(self, directory):
        document = self.load(directory, "stress.json")
        document["serialized_control_overlap_rejected"] = False
        self.store(directory, "stress.json", document)

    def mutate_later_failure_prefix(self, directory):
        document = self.load(directory, "minimize.json")
        document["later_failure_preservation"]["fixture_actions"] = 500
        self.store(directory, "minimize.json", document)

    def mutate_qualification_distinct_total(self, directory):
        document = self.load(directory, "qualification.json")
        document["distinct_actions"] = 100001
        self.store(directory, "qualification.json", document)

    def mutate_qualification_coverage_total(self, directory):
        document = self.load(directory, "qualification.json")
        document["coverage"]["submit"] += 1
        self.store(directory, "qualification.json", document)

    def mutate_drain_failure_phase(self, directory):
        document = self.load(directory, "minimize.json")
        document["drain_failure"]["failure_phase"] = "snapshot"
        self.store(directory, "minimize.json", document)

    def mutate_invalid_profile_digest_control(self, directory):
        document = self.load(directory, "minimize.json")
        document["invalid_fixtures"]["profile_mismatch_replay_exit_2"] = False
        self.store(directory, "minimize.json", document)

    def test_manifest_valid_and_mutations(self):
        with tempfile.TemporaryDirectory() as root:
            repo = os.path.join(root, "repo")
            os.makedirs(repo)
            env = dict(os.environ)
            env.update({
                "GIT_AUTHOR_NAME": "EdgeLLM contributors",
                "GIT_AUTHOR_EMAIL": "dev@edgellm.invalid",
                "GIT_COMMITTER_NAME": "EdgeLLM contributors",
                "GIT_COMMITTER_EMAIL": "dev@edgellm.invalid",
            })

            def git(*argv):
                result = subprocess.run(
                    ["git", "-C", repo] + list(argv),
                    capture_output=True, text=True, env=env)
                self.assertEqual(result.returncode, 0, result.stderr)
                return result.stdout.strip()

            git("init", "-q")
            raw_rel = "artifacts/M2/M2.05/raw/linux-arm64-debug/acceptance.log"
            input_rel = "configs/test_profiles/lifecycle.json"
            summary_rel = "artifacts/M2/M2.05/gate.json"
            for relative, text in (
                    (raw_rel, "100% tests passed\n"),
                    (input_rel, '{"schema":1}\n'),
                    (summary_rel, '{"work_package":"M2.05","status":"PASS"}\n')):
                path = os.path.join(repo, relative)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "w", encoding="utf-8") as handle:
                    handle.write(text)
            git("add", "-A")
            git("commit", "-q", "-m", "synthetic")
            commit = git("rev-parse", "HEAD")

            raw_bytes = open(os.path.join(repo, raw_rel), "rb").read()
            input_bytes = open(os.path.join(repo, input_rel), "rb").read()
            summary_bytes = open(os.path.join(repo, summary_rel), "rb").read()
            manifest = {
                "schema": 1,
                "work_package": "M2.05",
                "revision": commit,
                "raw_snapshot": commit,
                "presets": ["linux-arm64-debug"],
                "inputs": [{
                    "path": input_rel,
                    "sha256": hashlib.sha256(input_bytes).hexdigest(),
                }],
                "summaries": [{
                    "path": summary_rel,
                    "sha256": hashlib.sha256(summary_bytes).hexdigest(),
                }],
                "raw": [{
                    "path": raw_rel,
                    "commit": commit,
                    "bytes": len(raw_bytes),
                    "sha256": hashlib.sha256(raw_bytes).hexdigest(),
                }],
            }
            manifest_path = os.path.join(repo, "manifest.json")
            with open(manifest_path, "w", encoding="utf-8") as handle:
                json.dump(manifest, handle)
            good = self.run_validator([
                "--manifest", manifest_path, "--repo-root", repo])
            self.assertEqual(good.returncode, 0, good.stderr)
            mutations = []
            mutations.append(("missing_raw_reference",
                              lambda m: m.update({"raw": []})))
            mutations.append(("missing_raw_object",
                              lambda m: m["raw"][0].update(
                                  {"path": "artifacts/missing.log"})))
            mutations.append(("tampered_raw_digest",
                              lambda m: m["raw"][0].update(
                                  {"sha256": "0" * 64})))
            mutations.append(("input_digest_mismatch",
                              lambda m: m["inputs"][0].update(
                                  {"sha256": "0" * 64})))
            mutations.append(("summary_digest_mismatch",
                              lambda m: m["summaries"][0].update(
                                  {"sha256": "0" * 64})))
            mutations.append(("missing_preset_raw",
                              lambda m: m["presets"].append(
                                  "linux-arm64-tsan")))
            for name, mutate in mutations:
                bad = copy.deepcopy(manifest)
                mutate(bad)
                bad_path = os.path.join(repo, name + ".json")
                with open(bad_path, "w", encoding="utf-8") as handle:
                    json.dump(bad, handle)
                result = self.run_validator([
                    "--manifest", bad_path, "--repo-root", repo])
                self.assertNotEqual(
                    result.returncode, 0,
                    "manifest mutation %s was accepted" % name)


def write_evidence_result(ok, failures):
    directory = os.environ.get("EDGELLM_M205_RESULTS")
    if not directory:
        return
    os.makedirs(directory, exist_ok=True)
    document = {
        "schema": 1,
        "case": "T-M2-05.evidence",
        "ok": ok,
        "check_failures": failures,
        "mutations_checked": 27,
    }
    with open(os.path.join(directory, "evidence.json"), "w",
              encoding="utf-8") as handle:
        json.dump(document, handle, sort_keys=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", default=".")
    args, remaining = parser.parse_known_args()
    program = unittest.main(
        argv=[sys.argv[0]] + remaining, exit=False, verbosity=2)
    ok = program.result.wasSuccessful()
    write_evidence_result(ok, len(program.result.failures) +
                          len(program.result.errors))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
