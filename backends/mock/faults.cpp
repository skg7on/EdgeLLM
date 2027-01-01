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

#include "mock/faults.hpp"

#include <string>

namespace edgellm::mock {

std::string_view phase_name(Phase phase) noexcept {
  switch (phase) {
  case Phase::estimate:
    return "estimate";
  case Phase::reserve:
    return "reserve";
  case Phase::prepare:
    return "prepare";
  case Phase::submit:
    return "submit";
  case Phase::poll:
    return "poll";
  case Phase::read_result:
    return "read_result";
  case Phase::release:
    return "release";
  case Phase::teardown:
    return "teardown";
  }
  return "unknown";
}

std::optional<Phase> phase_from(const std::string_view name) {
  for (const Phase phase :
       {Phase::estimate, Phase::reserve, Phase::prepare, Phase::submit,
        Phase::poll, Phase::read_result, Phase::release, Phase::teardown}) {
    if (phase_name(phase) == name) {
      return phase;
    }
  }
  return std::nullopt;
}

std::string_view fault_name(Fault fault) noexcept {
  switch (fault) {
  case Fault::none:
    return "none";
  case Fault::oom:
    return "oom";
  case Fault::failed_prepare:
    return "failed_prepare";
  case Fault::submit_no_work:
    return "submit_no_work";
  case Fault::delayed_ready:
    return "delayed_ready";
  case Fault::poll_timeout:
    return "poll_timeout";
  case Fault::cancelled:
    return "cancelled";
  case Fault::partial_write:
    return "partial_write";
  case Fault::bad_processed_count:
    return "bad_processed_count";
  case Fault::bad_generation:
    return "bad_generation";
  case Fault::bad_epoch:
    return "bad_epoch";
  case Fault::lost_event:
    return "lost_event";
  case Fault::device_lost:
    return "device_lost";
  case Fault::failed_teardown:
    return "failed_teardown";
  case Fault::refused_close:
    return "refused_close";
  }
  return "unknown";
}

std::optional<Fault> fault_from(std::string_view name) {
  for (const Fault fault :
       {Fault::oom, Fault::failed_prepare, Fault::submit_no_work,
        Fault::delayed_ready, Fault::poll_timeout, Fault::cancelled,
        Fault::partial_write, Fault::bad_processed_count, Fault::bad_generation,
        Fault::bad_epoch, Fault::lost_event, Fault::device_lost,
        Fault::failed_teardown, Fault::refused_close}) {
    if (fault_name(fault) == name) {
      return fault;
    }
  }
  return std::nullopt;
}

namespace {

[[nodiscard]] bool matches(const CommandKey &rule, Phase rule_phase,
                           const CommandKey &key, Phase phase) noexcept {
  if (rule_phase != phase) {
    return false;
  }
  return (rule.request == 0 || rule.request == key.request) &&
         (rule.step == 0 || rule.step == key.step);
}

} // namespace

Result<FaultScript> FaultScript::from(std::span<const FaultRule> input) {
  FaultScript script;
  script.rules_.reserve(input.size());
  for (const FaultRule &rule : input) {
    if (rule.fault == Fault::none) {
      return fail<FaultScript>(
          Error(StatusCode::invalid_argument, "faults: empty fault rule"));
    }
    if (phase_name(rule.phase) == "unknown") {
      return fail<FaultScript>(
          Error(StatusCode::invalid_argument, "faults: unknown phase"));
    }
    if (fault_name(rule.fault) == "unknown") {
      return fail<FaultScript>(
          Error(StatusCode::invalid_argument, "faults: unknown fault"));
    }
    for (const Rule &existing : script.rules_) {
      if (existing.phase != rule.phase) {
        continue;
      }
      if (existing.key.request == rule.key.request &&
          existing.key.step == rule.key.step) {
        return fail<FaultScript>(Error(StatusCode::invalid_argument,
                                       "faults: duplicate rule phase key"));
      }
      const bool overlaps_request = existing.key.request == 0 ||
                                    rule.key.request == 0 ||
                                    existing.key.request == rule.key.request;
      const bool overlaps_step = existing.key.step == 0 || rule.key.step == 0 ||
                                 existing.key.step == rule.key.step;
      if (overlaps_request && overlaps_step) {
        return fail<FaultScript>(Error(StatusCode::invalid_argument,
                                       "faults: ambiguous phase match"));
      }
    }
    Rule rule_copy;
    rule_copy.key = rule.key;
    rule_copy.phase = rule.phase;
    rule_copy.fault = rule.fault;
    rule_copy.mandatory = rule.mandatory;
    script.rules_.push_back(rule_copy);
  }
  return ok(std::move(script));
}

std::optional<Fault> FaultScript::take(CommandKey key, Phase phase) {
  for (Rule &rule : rules_) {
    if (rule.consumed) {
      continue;
    }
    if (!matches(rule.key, rule.phase, key, phase)) {
      continue;
    }
    rule.consumed = true;
    ++consumed_;
    return rule.fault;
  }
  return std::nullopt;
}

Result<void> FaultScript::finish() const {
  for (const Rule &rule : rules_) {
    if (rule.mandatory && !rule.consumed) {
      return fail<void>(
          Error(StatusCode::internal_invariant,
                std::string("faults: unconsumed mandatory rule at ") +
                    std::string(phase_name(rule.phase)) + " for rule " +
                    std::to_string(rule.key.request) + "/" +
                    std::to_string(rule.key.step)));
    }
  }
  return ok();
}

} // namespace edgellm::mock
