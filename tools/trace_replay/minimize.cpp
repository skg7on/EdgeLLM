// Copyright 2026 EdgeLLM contributors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "trace_replay/minimize.hpp"

#include <algorithm>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "model/canonical_json.hpp"
#include "model/json.hpp"
#include "model/limits.hpp"
#include "model/sha256.hpp"
#include "trace_replay/runner.hpp"
#include "trace_replay/trace.hpp"

namespace edgellm::replay {
namespace {

[[nodiscard]] Limits document_limits(std::size_t bytes) {
  Limits limits;
  limits.max_manifest_bytes =
      std::max<std::uint64_t>(limits.max_manifest_bytes, bytes + 1);
  limits.max_json_nodes = std::max<std::uint64_t>(limits.max_json_nodes, bytes);
  return limits;
}

struct EpisodeOutcome {
  std::vector<Transition> rows;
  RunSummary summary;
  std::map<std::uint64_t, std::uint64_t> arrival_ordinals;
  bool base_clean = false;
};

struct Evaluation {
  bool reproduced = false;
  bool base_clean = true;
  bool legal = true;
  bool prefix_clean = false;
  bool valid = false;
  bool execution_failed = false;
  bool drain = false;
  FailureSignature observed;
  std::size_t target_episode = 0;
  std::string trace_digest;
};

std::string eval_digest(const std::vector<EpisodeOutcome> &outcomes) {
  std::string digest;
  for (const EpisodeOutcome &outcome : outcomes) {
    for (const Transition &row : outcome.rows) {
      const auto line = encode_row(row);
      digest += line ? line.value() : std::string();
      digest += '\n';
    }
    digest += "--\n";
  }
  return sha256_hex(digest);
}

bool run_base(const Scenario &scenario, std::vector<EpisodeOutcome> &outcomes) {
  outcomes.clear();
  for (const Episode &episode : scenario.episodes) {
    RunOptions options;
    options.faults = episode.faults;
    options.eos = episode.eos;
    options.synthetic_drain_leak = scenario.synthetic_drain_leak;
    MemorySink sink;
    auto summary = run(scenario.profile, episode.actions, sink, options);
    if (!summary) {
      return false;
    }
    EpisodeOutcome outcome;
    outcome.rows = sink.rows();
    outcome.summary = summary.value();
    for (const auto &[arrival, ordinal] : outcome.summary.arrival_ordinals) {
      outcome.arrival_ordinals[arrival] = ordinal;
    }
    outcome.base_clean = outcome.summary.ok && outcome.summary.violations == 0;
    outcomes.push_back(std::move(outcome));
  }
  return true;
}

struct InjectedStream {
  bool valid = false;
  bool dangling = false;
  bool prefix_clean = false;
  std::size_t inserted_index = 0;
  std::optional<Violation> violation;
  std::uint64_t target_ordinal = 0;
  Transition violating_row;
};

InjectedStream apply_injection(const EpisodeOutcome &outcome,
                               const Injection &injection,
                               const Checker::Limits &limits) {
  InjectedStream result;
  const auto mapped = outcome.arrival_ordinals.find(injection.arrival_id);
  if (mapped == outcome.arrival_ordinals.end()) {
    result.dangling = true;
    return result;
  }
  result.target_ordinal = mapped->second;
  std::vector<Transition> mutated = outcome.rows;
  if (injection.kind == InjectionKind::illegal_reclaim) {
    std::size_t lease_index = 0;
    bool lease_found = false;
    for (std::size_t index = 0; index < mutated.size(); ++index) {
      if (mutated[index].kind == TransitionKind::lease_acquire &&
          mutated[index].request == result.target_ordinal) {
        lease_index = index;
        lease_found = true;
        break;
      }
    }
    if (!lease_found) {
      return result;
    }
    const Transition lease = mutated[lease_index];
    std::size_t fence_index = 0;
    bool fence_found = false;
    for (std::size_t index = lease_index + 1; index < mutated.size(); ++index) {
      if (mutated[index].kind == TransitionKind::fence &&
          mutated[index].request == lease.request &&
          mutated[index].command == lease.command &&
          mutated[index].allocation != 0) {
        fence_index = index;
        fence_found = true;
        break;
      }
    }
    if (!fence_found) {
      return result;
    }
    const Transition fence = mutated[fence_index];
    Transition bad;
    bad.kind = TransitionKind::reclaim;
    bad.request = fence.request;
    bad.slot = fence.slot;
    bad.generation = fence.generation;
    bad.epoch = fence.epoch;
    bad.command = fence.command;
    bad.device = fence.device;
    bad.allocation = fence.allocation;
    bad.allocation_generation = fence.allocation_generation;
    bad.proof = proof_fenced | proof_physical_release;
    bad.proof_device = fence.device;
    bad.proof_allocation = fence.allocation;
    bad.proof_generation = fence.allocation_generation;
    result.inserted_index = fence_index;
    mutated.insert(mutated.begin() + static_cast<std::ptrdiff_t>(fence_index),
                   bad);
  } else {
    std::size_t terminal_index = 0;
    bool found = false;
    for (std::size_t index = 0; index < mutated.size(); ++index) {
      if (mutated[index].kind == TransitionKind::publish_terminal &&
          mutated[index].request == result.target_ordinal) {
        terminal_index = index;
        found = true;
        break;
      }
    }
    if (!found) {
      return result;
    }
    Transition duplicate = mutated[terminal_index];
    duplicate.epoch = duplicate.epoch == 0 ? 1 : duplicate.epoch + 1;
    duplicate.reason = TerminalReason::cancelled;
    duplicate.status = StatusCode::cancelled;
    result.inserted_index = terminal_index + 1;
    mutated.insert(mutated.begin() +
                       static_cast<std::ptrdiff_t>(terminal_index + 1),
                   duplicate);
  }
  const std::size_t inserted_index = result.inserted_index;
  for (std::size_t index = 0; index < mutated.size(); ++index) {
    mutated[index].seq = index + 1;
  }
  result.valid = true;
  Checker checker(limits);
  bool prefix_ok = true;
  for (std::size_t index = 0; index < inserted_index; ++index) {
    if (checker.observe(mutated[index])) {
      prefix_ok = false;
      break;
    }
  }
  result.prefix_clean = prefix_ok;
  if (!prefix_ok) {
    return result;
  }
  for (std::size_t index = inserted_index; index < mutated.size(); ++index) {
    if (auto violation = checker.observe(mutated[index])) {
      result.violation = violation;
      result.violating_row = mutated[index];
      break;
    }
  }
  if (!result.violation) {
    result.violation = checker.finish();
  }
  return result;
}

bool is_known_phase(std::string_view phase) {
  constexpr std::string_view kPhases[] = {
      "admission", "reserve",  "submit",   "cancel",       "deadline",
      "preempt",   "stop",     "progress", "publication",  "delivery",
      "fence",     "decision", "retire",   "reclaim",      "rollback",
      "teardown",  "release",  "settle",   "allocation",   "lease",
      "snapshot",  "detach",   "pressure", "device_ready", "drain"};
  for (const std::string_view known : kPhases) {
    if (phase == known) {
      return true;
    }
  }
  return false;
}

bool validate_references(const Scenario &scenario,
                         const FailureSignature &signature) {
  std::set<std::uint64_t> arrivals;
  for (const Episode &episode : scenario.episodes) {
    for (const ScheduledAction &action : episode.actions) {
      if (const auto *arrival =
              std::get_if<mock::ArrivalAction>(&action.action)) {
        arrivals.insert(arrival->arrival_id);
      }
    }
  }
  if (!signature.phase.empty() && !is_known_phase(signature.phase)) {
    return false;
  }
  if (signature.target_arrival != 0 &&
      arrivals.count(signature.target_arrival) == 0) {
    return false;
  }
  for (const Injection &injection : scenario.injections) {
    if (arrivals.count(injection.arrival_id) == 0) {
      return false;
    }
  }
  return true;
}

bool run_second_pass(const Scenario &scenario,
                     std::vector<EpisodeOutcome> &outcomes) {
  outcomes.clear();
  for (const Episode &episode : scenario.episodes) {
    const Episode executed =
        apply_second_pass_transform(episode, scenario.second_pass_transform);
    RunOptions options;
    options.faults = episode.faults;
    options.eos = episode.eos;
    options.synthetic_drain_leak = scenario.synthetic_drain_leak;
    MemorySink sink;
    auto summary = run(scenario.profile, executed.actions, sink, options);
    if (!summary) {
      return false;
    }
    EpisodeOutcome outcome;
    outcome.rows = sink.rows();
    outcome.summary = summary.value();
    for (const auto &[arrival, ordinal] : outcome.summary.arrival_ordinals) {
      outcome.arrival_ordinals[arrival] = ordinal;
    }
    outcome.base_clean = outcome.summary.ok && outcome.summary.violations == 0;
    outcomes.push_back(std::move(outcome));
  }
  return true;
}

std::uint64_t arrival_of_request(
    const std::map<std::uint64_t, std::uint64_t> &arrival_ordinals,
    std::uint64_t request_ordinal) {
  for (const auto &[arrival, ordinal] : arrival_ordinals) {
    if (ordinal == request_ordinal) {
      return arrival;
    }
  }
  return 0;
}

Evaluation evaluate(const Scenario &scenario,
                    const FailureSignature &signature) {
  Evaluation eval;
  if (!validate_references(scenario, signature)) {
    eval.legal = false;
    eval.base_clean = false;
    return eval;
  }
  std::vector<EpisodeOutcome> outcomes;
  if (!run_base(scenario, outcomes)) {
    eval.base_clean = false;
    eval.execution_failed = true;
    return eval;
  }
  for (const EpisodeOutcome &outcome : outcomes) {
    if (!outcome.base_clean) {
      eval.base_clean = false;
    }
  }
  eval.trace_digest = eval_digest(outcomes);
  std::vector<EpisodeOutcome> second;
  bool have_second = false;
  if (scenario.second_pass_transform != SecondPassTransform::none) {
    if (run_second_pass(scenario, second) && second.size() == outcomes.size()) {
      have_second = true;
      eval.trace_digest = sha256_hex(eval.trace_digest + eval_digest(second));
    } else {
      eval.execution_failed = true;
    }
  }
  const Checker::Limits limits{scenario.profile.application_bytes,
                               scenario.profile.slot_limit};

  // 1. Synthetic observation injections.
  for (std::size_t episode_index = 0; episode_index < outcomes.size();
       ++episode_index) {
    const EpisodeOutcome &outcome = outcomes[episode_index];
    for (const Injection &injection : scenario.injections) {
      if (signature.target_arrival != 0 &&
          injection.arrival_id != signature.target_arrival) {
        continue;
      }
      const InjectedStream injected =
          apply_injection(outcome, injection, limits);
      if (injected.dangling) {
        // An injection targets one logical arrival; episodes that do not
        // contain that arrival are unaffected.
        continue;
      }
      if (!injected.valid || !injected.violation) {
        continue;
      }
      const Violation &violation = *injected.violation;
      const bool drain = violation.seq == 0;
      if (!drain) {
        if (!injected.violating_row.seq) {
          continue;
        }
        const std::size_t row_index =
            static_cast<std::size_t>(violation.seq - 1);
        if (row_index < injected.inserted_index) {
          continue;
        }
      }
      if (violation.code != signature.code) {
        continue;
      }
      const std::string observed_phase =
          drain ? std::string("drain")
                : std::string(phase_for_kind(injected.violating_row.kind));
      if (!signature.phase.empty() && observed_phase != signature.phase) {
        continue;
      }
      if (!signature.differing_field.empty()) {
        continue;
      }
      if (!drain && injected.violating_row.request != injected.target_ordinal) {
        continue;
      }
      if (signature.target_arrival != 0 &&
          signature.target_arrival != injection.arrival_id) {
        continue;
      }
      eval.reproduced = true;
      eval.prefix_clean = injected.prefix_clean;
      eval.valid = eval.base_clean && injected.prefix_clean;
      eval.drain = drain;
      eval.observed.code = violation.code;
      eval.observed.phase = observed_phase;
      eval.observed.target_arrival = injection.arrival_id;
      eval.target_episode = episode_index;
      return eval;
    }
  }

  // 2. Observed invariant violation in a clean-input trace (base pass, or the
  // recorded second-pass comparison input when a transform is present).
  if (signature.differing_field.empty()) {
    const auto check_violations =
        [&](const std::vector<EpisodeOutcome> &set) -> bool {
      for (std::size_t episode_index = 0; episode_index < set.size();
           ++episode_index) {
        const EpisodeOutcome &outcome = set[episode_index];
        if (!outcome.summary.first_violation) {
          continue;
        }
        const Violation &violation = *outcome.summary.first_violation;
        if (violation.code != signature.code) {
          continue;
        }
        // A sequence of zero identifies an end-only violation detected at
        // full drain. Represent it explicitly as the `drain` phase and verify
        // that every preceding observation is clean before accepting it.
        const bool drain = violation.seq == 0;
        if (!drain && violation.seq > outcome.rows.size()) {
          continue;
        }
        std::string phase;
        std::uint64_t request = violation.request;
        if (drain) {
          phase = "drain";
        } else {
          const Transition &row =
              outcome.rows[static_cast<std::size_t>(violation.seq - 1)];
          phase = std::string(phase_for_kind(row.kind));
          request = row.request != 0 ? row.request : violation.request;
        }
        if (!signature.phase.empty() && phase != signature.phase) {
          continue;
        }
        const std::uint64_t arrival =
            arrival_of_request(outcome.arrival_ordinals, request);
        if (signature.target_arrival != 0 &&
            arrival != signature.target_arrival) {
          continue;
        }
        Checker checker(limits);
        bool prefix_ok = true;
        const std::size_t clean_rows =
            drain ? outcome.rows.size()
                  : static_cast<std::size_t>(violation.seq - 1);
        for (std::size_t index = 0; index < clean_rows; ++index) {
          if (checker.observe(outcome.rows[index])) {
            prefix_ok = false;
            break;
          }
        }
        if (drain) {
          if (!prefix_ok) {
            continue;
          }
          const std::optional<Violation> residual = checker.finish();
          if (!residual || residual->code != signature.code) {
            continue;
          }
        }
        eval.reproduced = true;
        eval.prefix_clean = prefix_ok;
        eval.valid = prefix_ok;
        eval.drain = drain;
        eval.observed.code = violation.code;
        eval.observed.phase = phase;
        eval.observed.target_arrival = arrival;
        eval.target_episode = episode_index;
        return true;
      }
      return false;
    };
    if (check_violations(outcomes)) {
      return eval;
    }
    if (have_second && check_violations(second)) {
      return eval;
    }
  }

  // 3. Observed trace divergence between two independent executions.
  if (!signature.differing_field.empty() && eval.base_clean) {
    if (!have_second) {
      if (run_second_pass(scenario, second) &&
          second.size() == outcomes.size()) {
        have_second = true;
        if (scenario.second_pass_transform == SecondPassTransform::none) {
          eval.trace_digest =
              sha256_hex(eval.trace_digest + eval_digest(second));
        }
      } else {
        eval.execution_failed = true;
      }
    }
    if (have_second) {
      for (std::size_t episode_index = 0; episode_index < outcomes.size();
           ++episode_index) {
        const RowMismatch mismatch = compare_traces(
            outcomes[episode_index].rows, second[episode_index].rows);
        if (mismatch.equal) {
          continue;
        }
        if (mismatch.field != signature.differing_field) {
          return eval;
        }
        Transition row;
        if (mismatch.index >= outcomes[episode_index].rows.size()) {
          if (!signature.phase.empty()) {
            return eval;
          }
        } else {
          row = outcomes[episode_index].rows[mismatch.index];
          const std::string phase = std::string(phase_for_kind(row.kind));
          if (!signature.phase.empty() && phase != signature.phase) {
            return eval;
          }
          eval.observed.phase = phase;
        }
        const std::uint64_t arrival = arrival_of_request(
            outcomes[episode_index].arrival_ordinals, row.request);
        if (signature.target_arrival != 0 &&
            arrival != signature.target_arrival) {
          return eval;
        }
        Checker checker_a(limits);
        Checker checker_b(limits);
        bool prefix_ok = true;
        for (std::size_t index = 0; index < mismatch.index; ++index) {
          if (checker_a.observe(outcomes[episode_index].rows[index]) ||
              checker_b.observe(second[episode_index].rows[index])) {
            prefix_ok = false;
            break;
          }
        }
        eval.reproduced = true;
        eval.prefix_clean = prefix_ok;
        eval.valid = prefix_ok;
        eval.observed.code = signature.code;
        eval.observed.target_arrival = arrival;
        eval.observed.differing_field = mismatch.field;
        eval.target_episode = episode_index;
        return eval;
      }
    }
  }
  return eval;
}

} // namespace

bool reproduces_failure(const Scenario &scenario,
                        const FailureSignature &signature, std::string *detail,
                        ReproductionStatus *status) {
  const Evaluation eval = evaluate(scenario, signature);
  const bool ok =
      eval.reproduced && eval.valid && eval.legal && !eval.execution_failed;
  if (status != nullptr) {
    if (!eval.legal) {
      *status = ReproductionStatus::invalid_input;
    } else if (eval.execution_failed) {
      *status = ReproductionStatus::execution_error;
    } else if (ok) {
      *status = ReproductionStatus::reproduced;
    } else if (eval.reproduced || !eval.base_clean) {
      *status = ReproductionStatus::observed_violation;
    } else {
      *status = ReproductionStatus::clean;
    }
  }
  if (!ok && detail != nullptr) {
    if (!eval.legal) {
      *detail = "invalid failure references";
    } else if (eval.execution_failed) {
      *detail = "base trace execution failed";
    } else if (eval.reproduced) {
      *detail = "failure prefix not clean";
    } else {
      *detail =
          eval.base_clean ? "signature not reproduced" : "base trace failed";
    }
  }
  return ok;
}

bool is_shutdown_action(const mock::ScheduledAction &scheduled) {
  return std::holds_alternative<mock::ShutdownAction>(scheduled.action);
}

bool has_shutdown(const std::vector<mock::ScheduledAction> &actions) {
  return std::any_of(actions.begin(), actions.end(), is_shutdown_action);
}

Result<Reproducer> minimize(const Scenario &scenario,
                            const FailureSignature &signature) {
  Reproducer result;
  result.original = scenario;
  result.minimized = scenario;
  result.signature = signature;
  auto encoded = encode_scenario(scenario);
  if (!encoded) {
    return fail<Reproducer>(encoded.error());
  }
  result.original_digest = sha256_hex(encoded.value());
  result.minimized_digest = result.original_digest;
  const Evaluation original = evaluate(scenario, signature);
  if (!original.legal) {
    return fail<Reproducer>(Error(StatusCode::invalid_argument,
                                  "minimize: invalid failure references"));
  }
  if (original.execution_failed) {
    return fail<Reproducer>(Error(StatusCode::internal_invariant,
                                  "minimize: scenario execution failed"));
  }
  result.reproduces = original.reproduced;
  result.predecessor_passes = original.reproduced && original.valid;
  if (!original.reproduced || !original.valid ||
      original.target_episode >= scenario.episodes.size()) {
    result.reduction_complete = false;
    return ok(result);
  }
  const std::size_t target_episode = original.target_episode;
  // For end-only (drain) violations retain the explicit shutdown action so
  // the reduced fixture preserves the drain barrier.
  const bool retain_shutdown =
      original.drain && has_shutdown(scenario.episodes[target_episode].actions);
  const auto reproduces_candidate =
      [&](const std::vector<mock::ScheduledAction> &modified) {
        if (retain_shutdown && !has_shutdown(modified)) {
          return false;
        }
        Scenario candidate = scenario;
        candidate.episodes[target_episode].actions = modified;
        const Evaluation evaluation = evaluate(candidate, signature);
        return evaluation.reproduced && evaluation.valid && evaluation.legal &&
               !evaluation.execution_failed &&
               (!original.drain || evaluation.drain);
      };
  std::vector<mock::ScheduledAction> actions =
      scenario.episodes[target_episode].actions;
  if (!actions.empty()) {
    std::size_t block = actions.size() < 2 ? 1 : actions.size() / 2;
    while (true) {
      bool removed = true;
      while (removed) {
        removed = false;
        if (block > actions.size()) {
          break;
        }
        for (std::size_t start = 0; start + block <= actions.size(); ++start) {
          std::vector<mock::ScheduledAction> modified = actions;
          modified.erase(modified.begin() + static_cast<std::ptrdiff_t>(start),
                         modified.begin() +
                             static_cast<std::ptrdiff_t>(start + block));
          if (reproduces_candidate(modified)) {
            actions = std::move(modified);
            removed = true;
            break;
          }
        }
      }
      if (block == 1) {
        break;
      }
      block /= 2;
    }
  }
  Scenario minimized = scenario;
  minimized.episodes[target_episode].actions = actions;
  const Evaluation recheck_a = evaluate(minimized, signature);
  const Evaluation recheck_b = evaluate(minimized, signature);
  const bool recheck_ok =
      recheck_a.reproduced && recheck_b.reproduced && recheck_a.valid &&
      recheck_b.valid && recheck_a.legal && recheck_b.legal &&
      !recheck_a.execution_failed && !recheck_b.execution_failed &&
      (!original.drain || (recheck_a.drain && recheck_b.drain)) &&
      recheck_a.trace_digest == recheck_b.trace_digest;
  bool no_removable = recheck_ok;
  if (recheck_ok) {
    for (std::size_t index = 0; index < actions.size(); ++index) {
      std::vector<mock::ScheduledAction> modified = actions;
      modified.erase(modified.begin() + static_cast<std::ptrdiff_t>(index));
      if (reproduces_candidate(modified)) {
        no_removable = false;
        break;
      }
    }
  }
  if (recheck_ok) {
    result.minimized = minimized;
    result.reproduces = true;
    result.no_removable_action = no_removable;
    auto minimized_encoded = encode_scenario(minimized);
    result.minimized_digest =
        minimized_encoded ? sha256_hex(minimized_encoded.value()) : "";
    result.reduction_complete = no_removable;
  } else {
    result.minimized = scenario;
    result.reproduces = false;
    result.no_removable_action = false;
    result.reduction_complete = false;
    result.minimized_digest = result.original_digest;
  }
  return ok(result);
}

Result<std::string> encode_fixture(const Scenario &scenario,
                                   const FailureSignature &signature) {
  if (scenario.profile.digest.empty()) {
    return fail<std::string>(
        Error(StatusCode::invalid_argument, "fixture: missing profile digest"));
  }
  auto encoded = encode_scenario(scenario);
  if (!encoded) {
    return fail<std::string>(encoded.error());
  }
  auto scenario_json = parse_bounded_json(
      encoded.value(), document_limits(encoded.value().size()));
  if (!scenario_json) {
    return fail<std::string>(scenario_json.error());
  }
  Json document = Json::object();
  document["scenario"] = std::move(scenario_json).value();
  Json binding = Json::object();
  binding["code"] = code_text(signature.code);
  binding["phase"] = signature.phase;
  binding["target_arrival"] = signature.target_arrival;
  binding["differing_field"] = signature.differing_field;
  document["signature"] = std::move(binding);
  document["profile_digest"] = scenario.profile.digest;
  return ok(canonical_json(document));
}

Result<std::pair<Scenario, FailureSignature>>
decode_fixture(std::string_view text, const Profile &profile) {
  auto parsed = parse_bounded_json(text, document_limits(text.size()));
  if (!parsed) {
    return fail<std::pair<Scenario, FailureSignature>>(parsed.error());
  }
  Json document = parsed.value();
  if (document.is_object() && document.contains("fixture") &&
      !document.contains("scenario")) {
    if (!document.contains("profile_digest") ||
        !document.at("profile_digest").is_string() ||
        document.at("profile_digest").get<std::string>() != profile.digest) {
      return fail<std::pair<Scenario, FailureSignature>>(Error(
          StatusCode::invalid_argument, "fixture: profile digest mismatch"));
    }
    document = document.at("fixture");
  }
  if (!document.is_object() || !document.contains("scenario") ||
      !document.contains("signature") || !document.contains("profile_digest")) {
    return fail<std::pair<Scenario, FailureSignature>>(
        Error(StatusCode::invalid_argument,
              "fixture: missing scenario, signature or profile digest"));
  }
  if (!document.at("profile_digest").is_string() ||
      document.at("profile_digest").get<std::string>() != profile.digest) {
    return fail<std::pair<Scenario, FailureSignature>>(Error(
        StatusCode::invalid_argument, "fixture: profile digest mismatch"));
  }
  auto scenario =
      decode_scenario(canonical_json(document.at("scenario")), profile);
  if (!scenario) {
    return fail<std::pair<Scenario, FailureSignature>>(scenario.error());
  }
  const Json &binding = document.at("signature");
  if (!binding.is_object() || !binding.contains("code") ||
      !binding.contains("phase") || !binding.contains("target_arrival") ||
      !binding.contains("differing_field") || !binding.at("code").is_string() ||
      !binding.at("phase").is_string() ||
      !binding.at("differing_field").is_string() ||
      !binding.at("target_arrival").is_number_integer()) {
    return fail<std::pair<Scenario, FailureSignature>>(
        Error(StatusCode::invalid_argument, "fixture: bad signature"));
  }
  const auto code = code_from(binding.at("code").get<std::string>());
  if (!code) {
    return fail<std::pair<Scenario, FailureSignature>>(
        Error(StatusCode::invalid_argument, "fixture: unknown failure code"));
  }
  FailureSignature signature;
  signature.code = code.value();
  signature.phase = binding.at("phase").get<std::string>();
  signature.target_arrival = static_cast<std::uint64_t>(
      binding.at("target_arrival").get<std::int64_t>());
  signature.differing_field = binding.at("differing_field").get<std::string>();
  return ok(std::pair<Scenario, FailureSignature>{std::move(scenario).value(),
                                                  signature});
}

Result<std::string> encode_reproducer(const Reproducer &reproducer) {
  auto fixture = encode_fixture(reproducer.minimized, reproducer.signature);
  if (!fixture) {
    return fail<std::string>(fixture.error());
  }
  auto fixture_json = parse_bounded_json(
      fixture.value(), document_limits(fixture.value().size()));
  if (!fixture_json) {
    return fail<std::string>(fixture_json.error());
  }
  Json document = Json::object();
  document["fixture"] = std::move(fixture_json).value();
  document["profile_digest"] = reproducer.original.profile.digest;
  document["generator_version"] = kGeneratorVersion;
  document["seed"] = reproducer.original.seed;
  document["original_digest"] = reproducer.original_digest;
  document["minimized_digest"] = reproducer.minimized_digest;
  document["reproduces"] = reproducer.reproduces;
  document["predecessor_passes"] = reproducer.predecessor_passes;
  document["no_removable_action"] = reproducer.no_removable_action;
  document["reduction_complete"] = reproducer.reduction_complete;
  return ok(canonical_json(document));
}

} // namespace edgellm::replay
