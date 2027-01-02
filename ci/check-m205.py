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

"""Strict offline validator for M2.05 replay qualification evidence.

Two modes:

  check-m205.py --preset PRESET --results DIR
      Validates the CTest inventory, executed JUnit cases, sanitizer build
      flags, captured logs and per-test structured summaries of one run.

  check-m205.py --manifest artifacts/M2/M2.05/gate-inputs.json [--repo-root ROOT]
      Verifies source input locks, summary digests and raw Git object
      references recorded in the package manifest.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET

EXPECTED_CASES = {
    "clock",
    "evidence",
    "faults",
    "invariants",
    "minimize",
    "qualification",
    "replay",
    "stress",
}

REQUIRED_PREDECESSORS = {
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
}

SANITIZER_PATTERN = re.compile(
    r"(AddressSanitizer|LeakSanitizer|ThreadSanitizer|"
    r"UndefinedBehaviorSanitizer|runtime error:|SUMMARY: (Address|Thread|Leak)"
    r"Sanitizer)"
)


class ValidationError(Exception):
    pass


def expect(condition, message):
    if not condition:
        raise ValidationError(message)


def load_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def expected_architecture(preset):
    if preset.startswith("linux-arm64-"):
        return "aarch64"
    if preset.startswith("macos-arm64-"):
        return "arm64"
    if preset.startswith("linux-x86_64-"):
        return "x86_64"
    raise ValidationError("unknown preset " + preset)


def validate_summary_common(name, document):
    expect(isinstance(document, dict), name + ": expected an object")
    expect(document.get("schema") == 1, name + ": wrong schema")
    expect(document.get("case") == "T-M2-05." + name, name + ": wrong case")
    expect(document.get("ok") is True, name + ": ok is not true")
    expect(document.get("check_failures") == 0,
           name + ": check failures present")


def validate_clock(document):
    expect(document.get("cost_ns_2_4_1") == 157, "clock: wrong cost")
    expect(document.get("tied_order_ok") is True, "clock: tied order failed")
    expect(document.get("arrival_ids") == [1, 2], "clock: arrival order")
    expect(document.get("invalid_scripts_rejected") is True,
           "clock: invalid scripts accepted")


def validate_invariants(document):
    expect(document.get("mutations_detected", 0) >= 10,
           "invariants: too few mutations detected")
    illegal = document.get("illegal_reclaim")
    expect(isinstance(illegal, dict), "invariants: missing illegal reclaim")
    expect(illegal.get("code") == "reclaim_while_leased",
           "invariants: wrong negative-control code")
    expect(illegal.get("seq") == 6, "invariants: wrong negative-control seq")
    expect(illegal.get("allocation") == 1,
           "invariants: wrong negative-control allocation")
    expect(illegal.get("valid_witness_clean") is True,
           "invariants: valid witness not clean")
    controls = document.get("checker_negative_controls", {})
    for key in ("wrong_proof_identity", "physical_peak_over_cap",
                "active_grants_at_final_drain",
                "rollback_after_accept_rejected",
                "teardown_wrong_device_rejected",
                "fence_request_generation_rejected",
                "oom_temporary_cleanup_accepted",
                "accepted_write_leased",
                "ledger_peak_over_cap_rejected",
                "ledger_peak_below_balances_rejected",
                "ledger_peak_regression_rejected"):
        expect(controls.get(key) is True,
               "invariants: missing checker control " + key)


def validate_faults(document):
    expect(document.get("replacement_peak_bytes") == 2976,
           "faults: replacement peak mismatch")
    expect(document.get("cap_accepted_at") == 2976, "faults: cap acceptance")
    expect(document.get("cap_refused_at") == 2975, "faults: cap refusal")
    expect(document.get("refused_release_retry") is True,
           "faults: refused release retry missing")
    expect(document.get("partial_failure_refund") is True,
           "faults: partial failure refund missing")
    families = document.get("fault_families")
    expect(isinstance(families, list) and families,
           "faults: missing fault families")
    required = {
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
    }
    missing = required - set(families)
    expect(not missing, "faults: missing families " + sorted(missing).__repr__())
    stale = document.get("stale_after_reuse", {})
    expect(stale.get("ok") is True and stale.get("successor_leases") == 1,
           "faults: stale after reuse assertion")
    sessions = document.get("two_sessions", {})
    expect(sessions.get("a_fault_hits") == 1
           and sessions.get("b_fault_hits") == 0,
           "faults: two-session isolation")
    expect(sessions.get("binding_cleared_on_failed_open") is True,
           "faults: failed open did not clear binding")


def validate_replay(document):
    deadline = document.get("deadline_at_fence", {})
    expect(deadline.get("expired_emitted") == 0,
           "replay: expired request emitted")
    expect(deadline.get("expired_terminals") == 1,
           "replay: expired request terminal count")
    expect(deadline.get("expired_deadline") is True,
           "replay: deadline terminal missing")
    expect(deadline.get("rows_equal") is True, "replay: replay divergence")
    expect(deadline.get("digest_a") == deadline.get("digest_b")
           and deadline.get("digest_a"), "replay: digest mismatch")
    expect(deadline.get("corrupted_seq", 0) > 0
           and deadline.get("corrupted_field"), "replay: comparator failed")
    expect(deadline.get("dropped") == 0, "replay: dropped rows")
    pressure = document.get("pressure_frontier", {})
    expect(pressure.get("preempt") is True, "replay: preemption missing")
    expect(pressure.get("physical_close_between_emits") is True,
           "replay: confirmed close missing")
    first_output = pressure.get("first_output", {})
    expect(first_output == {
        "prompt_len": 5,
        "history_len": 6,
        "committed_kv": 5,
        "emitted": 1,
        "position": 5,
    }, "replay: first output frontier mismatch")
    expect(pressure.get("next_committed") == 6
           and pressure.get("next_emitted") == 2,
           "replay: recovered frontier mismatch")
    expect(pressure.get("output_matches_uninterrupted") is True,
           "replay: frontier diverged from uninterrupted")
    expect(pressure.get("emitted_tokens_compared", 0) > 0,
           "replay: pressure tokens not compared in memory")
    mutation = pressure.get("early_reclaim_mutation", {})
    expect(mutation.get("code") == "reclaim_while_leased",
           "replay: negative control absent")
    fresh = document.get("fresh_replay", {})
    expect(fresh.get("rows_equal") is True
           and fresh.get("digest_a") == fresh.get("digest_b")
           and fresh.get("digest_a"), "replay: fresh replay mismatch")
    expect(fresh.get("dropped") == 0 and fresh.get("rows_a", 0) > 0,
           "replay: fresh replay dropped or empty")
    privacy = document.get("privacy", {})
    for key in ("forbidden_fields_absent", "extra_property_rejected",
                "unknown_version_rejected", "truncated_record_rejected"):
        expect(privacy.get(key) is True, "replay: privacy " + key)
    readiness = document.get("readiness_identity", {})
    expect(readiness.get("stale_ready_after_deadline_emitted") == 0,
           "replay: stale readiness emitted")
    expect(readiness.get("stale_ready_after_deadline_expired") is True,
           "replay: stale readiness did not expire")
    expect(readiness.get("stale_ready_after_deadline_skipped", 0) >= 1,
           "replay: stale readiness not reported skipped")
    expect(readiness.get("early_stale_ready_skipped", 0) >= 1,
           "replay: early stale readiness not skipped")
    expect(readiness.get("virtual_cost_measured") is True,
           "replay: virtual readiness cost not measured")
    expect(readiness.get("padding_attempts") == 100000
           and readiness.get("padding_executed", 100) <= 4
           and readiness.get("padding_skipped", 0) >= 99995
           and readiness.get("padding_does_not_qualify") is True,
           "replay: stale padding qualification check")
    expect(readiness.get("live_poll_attempts") == 100001
           and readiness.get("live_poll_executed", 100) <= 1
           and readiness.get("live_poll_empty") == 100000
           and readiness.get("live_poll_does_not_qualify") is True,
           "replay: live pending poll qualification check")
    serialization = document.get("serialization", {})
    expect(serialization.get("scenarios_checked", 0) >= 5
           and serialization.get("checker_results_identical") is True
           and serialization.get("reencoded_equal") is True
           and serialization.get("mutated_violation_preserved") is True,
           "replay: serialized trace checker equivalence")
    fault_identity = document.get("fault_identity", {})
    expect(fault_identity.get("mandatory_unknown_fault_rejected") is True,
           "replay: mandatory missed fault accepted")
    expect(fault_identity.get("stable_binding_hits") == 1,
           "replay: stable fault binding mismatch")
    sink_errors = document.get("sink_errors", {})
    expect(sink_errors.get("failing_sink_rejected") is True
           and sink_errors.get("dropped_sink_failed_run") is True
           and sink_errors.get("dropped_sink_reported", 0) >= 3,
           "replay: sink error accounting")


def validate_minimize(document):
    for key in ("reproduces", "predecessor_passes", "no_removable_action",
                "reduction_complete", "golden_vector_ok"):
        expect(document.get(key) is True, "minimize: " + key)
    expect(document.get("minimized_actions", 99)
           < document.get("original_actions", 0),
           "minimize: reducer did not shrink input")
    expect(document.get("original_digest")
           != document.get("minimized_digest"),
           "minimize: input digest unchanged")
    expect(document.get("original_digest") and document.get("minimized_digest"),
           "minimize: missing digests")
    expect(document.get("wrong_target_rejected") is True
           and document.get("dangling_injection_rejected") is True,
           "minimize: invalid target or injection accepted")
    preserved = document.get("failure_preservation", {})
    for key in ("failure_preserved", "failure_fixture_exists",
                "pass1_trace_preserved", "pass2_trace_preserved",
                "episode_input_preserved", "minimized_reproduces",
                "minimized_complete", "fixture_round_trips",
                "transform_recipe_preserved",
                "minimized_fixture_round_trips"):
        expect(preserved.get(key) is True,
               "minimize: failure preservation " + key)
    expect(preserved.get("differing_field"),
           "minimize: missing differing field")
    expect(preserved.get("cli_failure_replay_exit") == 1
           and preserved.get("cli_minimize_exit") == 0
           and preserved.get("cli_minimized_replay_exit") == 1,
           "minimize: CLI failure reproduction exits")
    later = document.get("later_failure_preservation", {})
    for key in ("failure_preserved", "failure_fixture_exists",
                "prefix_trimmed", "recipe_preserved", "fixture_round_trips",
                "passing_episode_files_pruned"):
        expect(later.get(key) is True,
               "minimize: later failure preservation " + key)
    expect(later.get("failing_episode") == 15
           and later.get("fixture_episodes") == 1
           and later.get("fixture_actions", 0) > 0
           and later.get("fixture_actions", 1000) < 100,
           "minimize: later failure episode prefix")
    expect(later.get("cli_failure_replay_exit") == 1
           and later.get("cli_minimize_exit") == 0
           and later.get("cli_minimized_replay_exit") == 1,
           "minimize: later failure CLI exits")
    drain = document.get("drain_failure", {})
    for key in ("failure_preserved", "failed_episode_violations_counted",
                "failure_fixture_has_shutdown", "minimized_retains_shutdown",
                "minimized_keeps_drain_leak"):
        expect(drain.get(key) is True, "minimize: drain failure " + key)
    expect(drain.get("failure_code") == "unsettled_grant"
           and drain.get("failure_phase") == "drain",
           "minimize: drain failure signature")
    expect(drain.get("minimized_actions", 0) >= 1
           and drain.get("minimized_actions", 99) <= 2,
           "minimize: drain failure minimized action count")
    expect(drain.get("cli_failure_replay_exit") == 1
           and drain.get("cli_minimize_exit") == 0
           and drain.get("cli_minimized_replay_exit") == 1,
           "minimize: drain failure CLI exits")
    invalid = document.get("invalid_fixtures", {})
    for key in ("wrong_target_replay_exit_2",
                "wrong_target_minimize_exit_2",
                "profile_digest_changes_with_cost",
                "profile_mismatch_replay_exit_2",
                "profile_mismatch_minimize_exit_2"):
        expect(invalid.get(key) is True,
               "minimize: invalid fixture handling " + key)


def validate_qualification(document):
    expect(document.get("generator_version") == 1,
           "qualification: generator version")
    expect(document.get("passes") == 2, "qualification: passes")
    expect(document.get("distinct_actions", 0) >= 100000,
           "qualification: below 100,000 operations")
    expect(document.get("qualifies") is True, "qualification: floor")
    expect(document.get("ok") is True, "qualification: campaign failed")
    coverage = document.get("coverage", {})
    for bucket in ("submit", "reserve", "preempt", "complete", "fail",
                   "reclaim", "cancel", "stop", "delayed_faults",
                   "reordered", "stale"):
        expect(coverage.get(bucket, 0) > 0,
               "qualification: missing coverage " + bucket)
    seeds = document.get("seeds", [])
    expect(isinstance(seeds, list) and len(seeds) >= 4,
           "qualification: missing seeds")
    seed_ids = {entry.get("seed") for entry in seeds}
    for fixed in (1801, 2003, 2004, 2005):
        expect(fixed in seed_ids, "qualification: missing fixed seed")
    totals = {"attempts": 0, "rejected": 0, "skipped": 0,
              "empty_polls": 0, "generated_events": 0,
              "executed_actions": 0}
    buckets = ("submit", "reserve", "preempt", "complete", "fail",
               "reclaim", "cancel", "stop", "delayed_faults", "reordered",
               "stale")
    coverage_totals = {bucket: 0 for bucket in buckets}
    for entry in seeds:
        expect(entry.get("executed_actions", 0) >= 25000,
               "qualification: seed below action floor")
        expect(entry.get("second_pass_actions") ==
               entry.get("executed_actions"),
               "qualification: second pass count mismatch")
        executed = entry.get("executed_actions", 0)
        rejected = entry.get("rejected", 0)
        skipped = entry.get("skipped", 0)
        empty_polls = entry.get("empty_polls", 0)
        attempts = entry.get("attempts", 0)
        expect(rejected > 0,
               "qualification: seed lacks typed rejection")
        expect(skipped > 0,
               "qualification: seed lacks skipped/shortfall accounting")
        expect(empty_polls > 0,
               "qualification: seed lacks empty poll reporting")
        expect(attempts == executed + rejected + skipped + empty_polls,
               "qualification: eligible action accounting mismatch")
        expect(entry.get("generated_events", 0) > 0,
               "qualification: missing generated events")
        expect(entry.get("episodes", 0) > 0,
               "qualification: missing episode count")
        expect(entry.get("inputs_equal") is True
               and entry.get("input_digest") ==
               entry.get("input_digest_second"),
               "qualification: regenerated input mismatch")
        expect(entry.get("traces_equal") is True
               and entry.get("trace_digest") ==
               entry.get("trace_digest_second") and
               entry.get("trace_digest"),
               "qualification: trace digest mismatch")
        expect(entry.get("violations") == 0 and entry.get("dropped") == 0,
               "qualification: violation or dropped row")
        expect(entry.get("ok") is True, "qualification: seed not ok")
        seed_coverage = entry.get("coverage")
        expect(isinstance(seed_coverage, dict),
               "qualification: seed lacks coverage buckets")
        for bucket in buckets:
            value = seed_coverage.get(bucket)
            expect(isinstance(value, int) and value >= 0,
                   "qualification: seed coverage " + bucket)
            coverage_totals[bucket] += value
        totals["attempts"] += attempts
        totals["rejected"] += rejected
        totals["skipped"] += skipped
        totals["empty_polls"] += empty_polls
        totals["generated_events"] += entry.get("generated_events", 0)
        totals["executed_actions"] += executed
    for key, value in totals.items():
        report_key = "distinct_actions" if key == "executed_actions" else key
        expect(document.get(report_key) == value,
               "qualification: aggregate " + report_key + " mismatch")
    for bucket in buckets:
        expect(coverage.get(bucket) == coverage_totals[bucket],
               "qualification: aggregate coverage " + bucket + " mismatch")
    expect(document.get("qualifies") ==
           (document.get("distinct_actions", 0) >= 100000),
           "qualification: qualification flag mismatch")
    expect(document.get("rejected", 0) > 0
           and document.get("skipped", 0) > 0
           and document.get("empty_polls", 0) > 0,
           "qualification: missing rejected/skipped/empty poll totals")


def validate_stress(document):
    expect(document.get("rounds", 0) >= 32, "stress: rounds")
    backends = document.get("backends", [])
    expect(isinstance(backends, list), "stress: backends")
    names = {entry.get("backend") for entry in backends}
    expect("mock" in names and "cpu_ref" in names,
           "stress: missing CPU or mock backend")
    for entry in backends:
        name = entry.get("backend")
        expect(entry.get("rounds", 0) >= 32, "stress: " + name + " rounds")
        expect(entry.get("accepted", 0) > 0, "stress: " + name + " accepted")
        expect(entry.get("terminals_delivered", 0) > 0,
               "stress: " + name + " terminals")
        expect(entry.get("owner_terminals") ==
               entry.get("accepted") and entry.get("accepted", 0) > 0,
               "stress: " + name + " owner publications")
        expect(entry.get("missing_owner_terminals") == 0
               and entry.get("duplicate_owner_terminals") == 0
               and entry.get("unknown_terminals") == 0,
               "stress: " + name + " owner publication mismatch")
        expect(entry.get("attached_expected_terminals") ==
               entry.get("terminals_delivered"),
               "stress: " + name + " detached obligation mismatch")
        expect(entry.get("post_close_rejections") ==
               entry.get("rounds"),
               "stress: " + name + " post-close rejection")
        expect(entry.get("post_close_accepts") == 0
               and entry.get("post_close_wrong_status") == 0,
               "stress: " + name + " post-close submission accepted")
        expect(entry.get("in_progress_rejections") ==
               entry.get("rounds"),
               "stress: " + name + " in-progress closure rejection")
        expect(entry.get("in_progress_accepts") == 0
               and entry.get("in_progress_wrong_status") == 0,
               "stress: " + name + " in-progress closure acceptance")
        expect(entry.get("max_concurrent_submits", 0) >= 2,
               "stress: " + name + " submit overlap not witnessed")
        expect(entry.get("overlap_witnessed", 0) > 0,
               "stress: " + name + " overlap")
        expect(entry.get("timeout_confirmations", 0) > 0,
               "stress: " + name + " shutdown timeout")
        expect(entry.get("duplicate_reader_terminals") == 0,
               "stress: " + name + " duplicate reader terminal")
        expect(entry.get("clean_drain") is True,
               "stress: " + name + " drain")
        expect(entry.get("repeated_positions") == 0,
               "stress: " + name + " repeated positions")
        expect(entry.get("post_terminal_events") == 0,
               "stress: " + name + " post-terminal event")
        expect(entry.get("duplicate_terminals") == 0,
               "stress: " + name + " duplicate terminal")
        handles = entry.get("handles_by_kind", [])
        expect(isinstance(handles, list) and len(handles) == 7
               and all(value == 0 for value in handles),
               "stress: " + name + " surviving handles")
        expect(entry.get("live_bytes") == 0, "stress: " + name + " live bytes")
        expect(entry.get("double_releases") == 0,
               "stress: " + name + " double releases")
        expect(entry.get("ok") is True, "stress: " + name + " not ok")
    shutdown = document.get("shutdown_while_leased", {})
    expect(shutdown.get("timeout") is True, "stress: shutdown did not time out")
    expect(shutdown.get("leases_retained") == 1,
           "stress: lease not retained")
    expect(shutdown.get("live_handles_after_drain") == 0,
           "stress: live handles after drain")
    expect(shutdown.get("red_control_rejected") is True,
           "stress: negative control not rejected")
    expect(document.get("owner_publications_independent") is True,
           "stress: independent publication audit not recorded")
    expect(document.get("serialized_control_overlap_rejected") is True,
           "stress: serialized submit control did not fail overlap")


VALIDATORS = {
    "clock": validate_clock,
    "evidence": lambda document: None,
    "faults": validate_faults,
    "invariants": validate_invariants,
    "minimize": validate_minimize,
    "qualification": validate_qualification,
    "replay": validate_replay,
    "stress": validate_stress,
}


def validate_results(preset, directory):
    expect(os.path.isdir(directory), "results directory missing")
    expected_names = {"T-M2-05." + suffix for suffix in EXPECTED_CASES}
    inventory_path = os.path.join(directory, "inventory.json")
    junit_path = os.path.join(directory, "tests.xml")
    environment_path = os.path.join(directory, "environment.json")
    log_path = os.path.join(directory, "acceptance.log")
    for path in (inventory_path, junit_path, environment_path, log_path):
        expect(os.path.isfile(path), "missing " + os.path.basename(path))

    inventory = load_json(inventory_path)
    test_names = [entry.get("name") for entry in inventory.get("tests", [])]
    expect(len(test_names) == len(set(test_names)),
           "inventory: duplicate test names")
    for required in REQUIRED_PREDECESSORS:
        expect(required in test_names,
               "inventory: missing predecessor " + required)
    for name in test_names:
        if name and name.startswith("T-M2-05."):
            expect("mlx" not in name,
                   "inventory: MLX case registered in portable inventory " +
                   name)
    for expected in expected_names:
        expect(expected in test_names, "inventory: missing " + expected)

    tree = ET.parse(junit_path)
    root = tree.getroot()
    cases = list(root.iter("testcase"))
    seen = {}
    for case in cases:
        name = case.get("name", "")
        if not name.startswith("T-M2-05."):
            continue
        expect(name in expected_names, "junit: unexpected case " + name)
        seen[name] = seen.get(name, 0) + 1
        expect(seen[name] == 1, "junit: duplicated case " + name)
        status = (case.get("status") or "").lower()
        expect(status not in ("notrun", "skipped"),
               "junit: skipped or not run " + name)
        for child in case:
            expect(child.tag not in ("failure", "error", "skipped"),
                   "junit: failed, errored or skipped " + name)
    expect(set(seen) == expected_names,
           "junit: executed case set mismatch: " +
           str(sorted(expected_names - set(seen))))

    environment = load_json(environment_path)
    expect(environment.get("schema") == 1, "environment: schema")
    expect(environment.get("preset") == preset, "environment: preset mismatch")
    expect(environment.get("architecture") == expected_architecture(preset),
           "environment: wrong architecture")
    flags = environment.get("cxx_flags", "")
    expect(isinstance(flags, str), "environment: missing cxx flags")
    if "asan" in preset:
        expect("-fsanitize=address" in flags and "undefined" in flags,
               "environment: ASan/UBSan flags not active")
    elif "tsan" in preset:
        expect("-fsanitize=thread" in flags,
               "environment: TSan flags not active")
    else:
        expect("-fsanitize" not in flags,
               "environment: sanitizer flags in an unsanitized preset")

    with open(log_path, "r", encoding="utf-8", errors="replace") as handle:
        log_text = handle.read()
    expect(log_text.strip() != "", "acceptance log empty")
    expect(not SANITIZER_PATTERN.search(log_text),
           "acceptance log contains a sanitizer diagnostic")

    for suffix in sorted(EXPECTED_CASES):
        path = os.path.join(directory, suffix + ".json")
        expect(os.path.isfile(path), "missing structured summary " + suffix)
        document = load_json(path)
        validate_summary_common(suffix, document)
        VALIDATORS[suffix](document)


def validate_manifest(manifest_path, repo_root):
    manifest = load_json(manifest_path)
    expect(isinstance(manifest, dict), "manifest: expected an object")
    expect(manifest.get("schema") == 1, "manifest: schema")
    expect(manifest.get("work_package") == "M2.05", "manifest: work package")
    expect(manifest.get("revision"), "manifest: missing revision")
    expect(manifest.get("raw_snapshot"), "manifest: missing raw snapshot")
    if repo_root is None:
        result = subprocess.run(
            ["git", "-C", os.path.dirname(os.path.abspath(manifest_path)),
             "rev-parse", "--show-toplevel"],
            capture_output=True, text=True)
        expect(result.returncode == 0, "manifest: cannot locate repository")
        repo_root = result.stdout.strip()

    inputs = manifest.get("inputs", [])
    expect(isinstance(inputs, list) and inputs, "manifest: missing inputs")
    for entry in inputs:
        path = os.path.join(repo_root, entry.get("path", ""))
        expect(os.path.isfile(path), "manifest: missing input " + str(entry))
        expect(sha256_file(path) == entry.get("sha256"),
               "manifest: input digest mismatch " + entry.get("path", ""))

    summaries = manifest.get("summaries", [])
    expect(isinstance(summaries, list) and summaries,
           "manifest: missing summaries")
    for entry in summaries:
        path = os.path.join(repo_root, entry.get("path", ""))
        expect(os.path.isfile(path), "manifest: missing summary " + str(entry))
        expect(sha256_file(path) == entry.get("sha256"),
               "manifest: summary digest mismatch " + entry.get("path", ""))

    raw_entries = manifest.get("raw", [])
    expect(isinstance(raw_entries, list) and raw_entries,
           "manifest: missing raw references")
    presets = manifest.get("presets", [])
    expect(isinstance(presets, list) and presets, "manifest: missing presets")
    covered = set()
    for entry in raw_entries:
        expect(entry.get("path") and entry.get("commit")
               and entry.get("sha256") and "bytes" in entry,
               "manifest: incomplete raw reference")
        commit = entry["commit"]
        path = entry["path"]
        check = subprocess.run(
            ["git", "-C", repo_root, "cat-file", "-e",
             commit + ":" + path],
            capture_output=True, text=True)
        expect(check.returncode == 0,
               "manifest: raw object missing " + commit + ":" + path)
        content = subprocess.run(
            ["git", "-C", repo_root, "show", commit + ":" + path],
            capture_output=True)
        expect(content.returncode == 0,
               "manifest: cannot read raw object " + path)
        expect(len(content.stdout) == entry["bytes"],
               "manifest: raw byte count mismatch " + path)
        expect(hashlib.sha256(content.stdout).hexdigest() == entry["sha256"],
               "manifest: raw digest mismatch " + path)
        for preset in presets:
            if ("/" + preset + "/") in path:
                covered.add(preset)
    for preset in presets:
        expect(preset in covered,
               "manifest: no raw reference for preset " + preset)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset")
    parser.add_argument("--results")
    parser.add_argument("--manifest")
    parser.add_argument("--repo-root")
    args = parser.parse_args()
    try:
        if args.manifest:
            expect(args.repo_root is not None or True, "")
            validate_manifest(args.manifest, args.repo_root)
        elif args.preset and args.results:
            validate_results(args.preset, args.results)
        else:
            raise ValidationError(
                "use --preset/--results or --manifest")
    except ValidationError as error:
        print("check-m205: FAIL: " + str(error), file=sys.stderr)
        return 1
    except (OSError, ValueError, KeyError, ET.ParseError) as error:
        print("check-m205: FAIL: " + str(error), file=sys.stderr)
        return 1
    print("check-m205: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
