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

#include "trace_replay/generator.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "model/canonical_json.hpp"
#include "model/json.hpp"
#include "model/limits.hpp"
#include "model/sha256.hpp"
#include "trace_replay/minimize.hpp"
#include "trace_replay/runner.hpp"
#include "trace_replay/trace.hpp"

namespace edgellm::replay {
namespace {

using edgellm::Json;

[[nodiscard]] Error invalid(std::string context) {
  return Error(StatusCode::invalid_argument, std::move(context));
}

// Bounds JSON parsing by the input size: node counts never exceed the byte
// count for the documents this module produces, while the byte cap remains
// bounded.
[[nodiscard]] Limits document_limits(std::size_t bytes) {
  Limits limits;
  limits.max_manifest_bytes =
      std::max<std::uint64_t>(limits.max_manifest_bytes, bytes + 1);
  limits.max_json_nodes = std::max<std::uint64_t>(limits.max_json_nodes, bytes);
  return limits;
}

std::optional<std::string> read_text_file(const std::string &path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    return std::nullopt;
  }
  std::ostringstream buffer;
  buffer << input.rdbuf();
  return buffer.str();
}

[[nodiscard]] ScheduledAction schedule(Tick tick, mock::Action action) {
  ScheduledAction scheduled;
  scheduled.tick = tick;
  scheduled.event_class = mock::class_of(action);
  scheduled.action = std::move(action);
  return scheduled;
}

[[nodiscard]] Json action_to_json(const ScheduledAction &scheduled) {
  Json object = Json::object();
  object["tick"] = scheduled.tick;
  std::visit(
      [&](const auto &value) {
        using T = std::decay_t<decltype(value)>;
        if constexpr (std::is_same_v<T, mock::ShutdownAction>) {
          object["kind"] = "shutdown";
        } else if constexpr (std::is_same_v<T, mock::CancelAction>) {
          object["kind"] = "cancel";
          object["request"] = value.request;
          object["generation"] = value.generation;
          object["detach"] = value.detach;
          object["arrival_id"] = value.arrival_id;
        } else if constexpr (std::is_same_v<T, mock::DeadlineAction>) {
          object["kind"] = "deadline";
          object["request"] = value.request;
          object["generation"] = value.generation;
          object["arrival_id"] = value.arrival_id;
        } else if constexpr (std::is_same_v<T, mock::PressureAction>) {
          object["kind"] = "pressure";
          object["footprint_bytes"] = value.footprint_bytes;
        } else if constexpr (std::is_same_v<T, mock::DeviceReadyAction>) {
          object["kind"] = "device_ready";
          object["request"] = value.request;
          object["step"] = value.step;
          object["command"] = value.command;
        } else if constexpr (std::is_same_v<T, mock::ArrivalAction>) {
          object["kind"] = "arrival";
          object["arrival_id"] = value.arrival_id;
          object["prompt_len"] = value.prompt_len;
          object["max_new_tokens"] = value.max_new_tokens;
          object["deadline_delay_ns"] = value.deadline_delay_ns;
          object["low_priority"] = value.low_priority;
        } else {
          object["kind"] = "reader_poll";
          object["request"] = value.request;
          object["reader"] = value.reader;
          object["arrival_id"] = value.arrival_id;
        }
      },
      scheduled.action);
  return object;
}

[[nodiscard]] Result<std::uint64_t>
get_u64(const Json &object, std::string_view key, const std::string &path) {
  const auto it = object.find(std::string(key));
  if (it == object.end()) {
    return fail<std::uint64_t>(invalid(path + ": missing " + std::string(key)));
  }
  if (it->is_number_unsigned()) {
    return ok(it->get<std::uint64_t>());
  }
  if (it->is_number_integer() && it->get<std::int64_t>() >= 0) {
    return ok(static_cast<std::uint64_t>(it->get<std::int64_t>()));
  }
  return fail<std::uint64_t>(
      invalid(path + ": bad integer " + std::string(key)));
}

[[nodiscard]] Result<bool> get_bool(const Json &object, std::string_view key,
                                    const std::string &path) {
  const auto it = object.find(std::string(key));
  if (it == object.end() || !it->is_boolean()) {
    return fail<bool>(invalid(path + ": bad boolean " + std::string(key)));
  }
  return ok(it->get<bool>());
}

[[nodiscard]] Result<ScheduledAction>
action_from_json(const Json &object, const std::string &path) {
  auto tick = get_u64(object, "tick", path);
  if (!tick) {
    return fail<ScheduledAction>(tick.error());
  }
  const auto kind_it = object.find("kind");
  if (kind_it == object.end() || !kind_it->is_string()) {
    return fail<ScheduledAction>(invalid(path + ": missing kind"));
  }
  const std::string kind = kind_it->get<std::string>();
  ScheduledAction scheduled;
  scheduled.tick = tick.value();
  if (kind == "shutdown") {
    scheduled.action = mock::ShutdownAction{};
  } else if (kind == "cancel") {
    auto request = get_u64(object, "request", path);
    auto generation = get_u64(object, "generation", path);
    auto arrival = get_u64(object, "arrival_id", path);
    auto detach = get_bool(object, "detach", path);
    if (!request || !generation || !arrival || !detach) {
      return fail<ScheduledAction>(invalid(path + ": bad cancel"));
    }
    scheduled.action = mock::CancelAction{request.value(), generation.value(),
                                          detach.value(), arrival.value()};
  } else if (kind == "deadline") {
    auto request = get_u64(object, "request", path);
    auto generation = get_u64(object, "generation", path);
    auto arrival = get_u64(object, "arrival_id", path);
    if (!request || !generation || !arrival) {
      return fail<ScheduledAction>(invalid(path + ": bad deadline"));
    }
    scheduled.action = mock::DeadlineAction{request.value(), generation.value(),
                                            arrival.value()};
  } else if (kind == "pressure") {
    auto footprint = get_u64(object, "footprint_bytes", path);
    if (!footprint) {
      return fail<ScheduledAction>(footprint.error());
    }
    scheduled.action = mock::PressureAction{footprint.value()};
  } else if (kind == "device_ready") {
    auto request = get_u64(object, "request", path);
    auto step = get_u64(object, "step", path);
    auto command = get_u64(object, "command", path);
    if (!request || !step || !command) {
      return fail<ScheduledAction>(invalid(path + ": bad device ready"));
    }
    scheduled.action =
        mock::DeviceReadyAction{request.value(), step.value(), command.value()};
  } else if (kind == "arrival") {
    auto arrival = get_u64(object, "arrival_id", path);
    auto prompt = get_u64(object, "prompt_len", path);
    auto max_new = get_u64(object, "max_new_tokens", path);
    auto delay = get_u64(object, "deadline_delay_ns", path);
    auto low = get_bool(object, "low_priority", path);
    if (!arrival || !prompt || !max_new || !delay || !low) {
      return fail<ScheduledAction>(invalid(path + ": bad arrival"));
    }
    scheduled.action = mock::ArrivalAction{
        arrival.value(), static_cast<std::uint32_t>(prompt.value()),
        static_cast<std::uint32_t>(max_new.value()), delay.value(),
        low.value()};
  } else if (kind == "reader_poll") {
    auto request = get_u64(object, "request", path);
    auto reader = get_u64(object, "reader", path);
    auto arrival = get_u64(object, "arrival_id", path);
    if (!request || !reader || !arrival) {
      return fail<ScheduledAction>(invalid(path + ": bad reader poll"));
    }
    scheduled.action = mock::ReaderPollAction{request.value(), reader.value(),
                                              arrival.value()};
  } else {
    return fail<ScheduledAction>(invalid(path + ": unknown action kind"));
  }
  scheduled.event_class = mock::class_of(scheduled.action);
  return ok(std::move(scheduled));
}

[[nodiscard]] Json fault_to_json(const mock::FaultRule &rule) {
  Json object = Json::object();
  object["request"] = rule.key.request;
  object["step"] = rule.key.step;
  object["phase"] = std::string(mock::phase_name(rule.phase));
  object["fault"] = std::string(mock::fault_name(rule.fault));
  object["mandatory"] = rule.mandatory;
  return object;
}

[[nodiscard]] Result<mock::FaultRule> fault_from_json(const Json &object,
                                                      const std::string &path) {
  auto request = get_u64(object, "request", path);
  auto step = get_u64(object, "step", path);
  auto mandatory = get_bool(object, "mandatory", path);
  const auto phase_it = object.find("phase");
  const auto fault_it = object.find("fault");
  if (!request || !step || !mandatory || phase_it == object.end() ||
      !phase_it->is_string() || fault_it == object.end() ||
      !fault_it->is_string()) {
    return fail<mock::FaultRule>(invalid(path + ": bad fault rule"));
  }
  const auto phase = mock::phase_from(phase_it->get<std::string>());
  const auto fault = mock::fault_from(fault_it->get<std::string>());
  if (!phase || !fault) {
    return fail<mock::FaultRule>(invalid(path + ": unknown fault phase"));
  }
  mock::FaultRule rule;
  rule.key = mock::CommandKey{request.value(), step.value()};
  rule.phase = phase.value();
  rule.fault = fault.value();
  rule.mandatory = mandatory.value();
  return ok(rule);
}

} // namespace

std::string code_text(Code code) { return std::string(code_name(code)); }

std::string_view transform_name(SecondPassTransform transform) noexcept {
  switch (transform) {
  case SecondPassTransform::none:
    return "none";
  case SecondPassTransform::shutdown_shift_1ns:
    return "shutdown_shift_1ns";
  case SecondPassTransform::first_arrival_shift_1ns:
    return "first_arrival_shift_1ns";
  }
  return "unknown";
}

std::optional<SecondPassTransform>
transform_from(std::string_view name) noexcept {
  for (const SecondPassTransform transform :
       {SecondPassTransform::none, SecondPassTransform::shutdown_shift_1ns,
        SecondPassTransform::first_arrival_shift_1ns}) {
    if (transform_name(transform) == name) {
      return transform;
    }
  }
  return std::nullopt;
}

Episode apply_second_pass_transform(const Episode &episode,
                                    SecondPassTransform transform) {
  if (transform == SecondPassTransform::none) {
    return episode;
  }
  Episode shifted = episode;
  if (transform == SecondPassTransform::shutdown_shift_1ns) {
    for (ScheduledAction &action : shifted.actions) {
      if (std::holds_alternative<mock::ShutdownAction>(action.action)) {
        action.tick += 1;
      }
    }
    return shifted;
  }
  for (ScheduledAction &action : shifted.actions) {
    if (std::holds_alternative<mock::ArrivalAction>(action.action)) {
      action.tick += 1;
      break;
    }
  }
  return shifted;
}

std::optional<Code> code_from(std::string_view text) {
  constexpr Code kAll[] = {Code::non_monotonic_sequence,
                           Code::unknown_request,
                           Code::unknown_command,
                           Code::unknown_allocation,
                           Code::unknown_grant,
                           Code::invalid_transition,
                           Code::arithmetic_overflow,
                           Code::cap_exceeded,
                           Code::slot_exhausted,
                           Code::duplicate_grant_settlement,
                           Code::unsettled_grant,
                           Code::reclaim_while_leased,
                           Code::release_while_leased,
                           Code::reclaim_without_proof,
                           Code::reclaim_live_charge,
                           Code::wrong_proof_identity,
                           Code::duplicate_free,
                           Code::charge_dropped_on_refused_close,
                           Code::lease_underflow,
                           Code::fence_missing,
                           Code::duplicate_emitted_position,
                           Code::emission_after_terminal,
                           Code::cursor_gap,
                           Code::cursor_regression,
                           Code::duplicate_terminal,
                           Code::missing_terminal,
                           Code::surviving_handle,
                           Code::slot_reuse_while_live,
                           Code::stale_generation,
                           Code::outstanding_lease};
  for (const Code code : kAll) {
    if (code_name(code) == text) {
      return code;
    }
  }
  return std::nullopt;
}

void Coverage::add(const Coverage &other) noexcept {
  submit += other.submit;
  reserve += other.reserve;
  preempt += other.preempt;
  complete += other.complete;
  fail += other.fail;
  reclaim += other.reclaim;
  cancel += other.cancel;
  stop += other.stop;
  delayed_faults += other.delayed_faults;
  reordered += other.reordered;
  stale += other.stale;
}

bool golden_vector_matches() noexcept {
  Rng rng(kGeneratorGolden.seed);
  for (const std::uint64_t expected : kGeneratorGolden.raw) {
    if (rng.next() != expected) {
      return false;
    }
  }
  Rng bounded(kGeneratorGolden.seed);
  for (std::size_t index = 0; index < kGeneratorGolden.bounds.size(); ++index) {
    if (bounded.bounded(kGeneratorGolden.bounds[index]) !=
        kGeneratorGolden.bounded[index]) {
      return false;
    }
  }
  return true;
}

bool qualifies(std::uint64_t executed_actions) noexcept {
  return executed_actions >= kQualificationActionFloor;
}

bool coverage_complete(const Coverage &coverage) noexcept {
  return coverage.submit > 0 && coverage.reserve > 0 && coverage.preempt > 0 &&
         coverage.complete > 0 && coverage.fail > 0 && coverage.reclaim > 0 &&
         coverage.cancel > 0 && coverage.stop > 0 &&
         coverage.delayed_faults > 0 && coverage.reordered > 0 &&
         coverage.stale > 0;
}

namespace {

Json scenario_json_value(const Scenario &scenario) {
  Json document = Json::object();
  document["generator_version"] = scenario.generator_version;
  document["seed"] = scenario.seed;
  document["requested_actions"] = scenario.requested_actions;
  document["second_pass_transform"] =
      std::string(transform_name(scenario.second_pass_transform));
  if (scenario.synthetic_drain_leak) {
    document["synthetic_drain_leak"] = true;
  }
  Json episodes = Json::array();
  for (const Episode &episode : scenario.episodes) {
    Json entry = Json::object();
    Json actions = Json::array();
    for (const ScheduledAction &action : episode.actions) {
      actions.push_back(action_to_json(action));
    }
    entry["actions"] = std::move(actions);
    Json faults = Json::array();
    for (const mock::FaultRule &rule : episode.faults) {
      faults.push_back(fault_to_json(rule));
    }
    entry["faults"] = std::move(faults);
    entry["eos"] = episode.eos ? Json(*episode.eos) : Json(nullptr);
    episodes.push_back(std::move(entry));
  }
  document["episodes"] = std::move(episodes);
  Json injections = Json::array();
  for (const Injection &injection : scenario.injections) {
    Json entry = Json::object();
    entry["arrival_id"] = injection.arrival_id;
    entry["kind"] = injection.kind == InjectionKind::illegal_reclaim
                        ? "illegal_reclaim"
                        : "duplicate_terminal";
    injections.push_back(std::move(entry));
  }
  document["injections"] = std::move(injections);
  return document;
}

} // namespace

Result<std::string> encode_scenario(const Scenario &scenario) {
  return ok(canonical_json(scenario_json_value(scenario)));
}

Result<Scenario> decode_scenario(std::string_view text,
                                 const Profile &profile) {
  auto parsed = parse_bounded_json(text, document_limits(text.size()));
  if (!parsed) {
    return fail<Scenario>(parsed.error());
  }
  const Json &document = parsed.value();
  if (!document.is_object()) {
    return fail<Scenario>(invalid("scenario: expected an object"));
  }
  Scenario scenario;
  scenario.profile = profile;
  auto version = get_u64(document, "generator_version", "scenario");
  if (!version || version.value() != kGeneratorVersion) {
    return fail<Scenario>(invalid("scenario: unknown generator version"));
  }
  scenario.generator_version = static_cast<std::uint32_t>(version.value());
  auto seed = get_u64(document, "seed", "scenario");
  auto requested = get_u64(document, "requested_actions", "scenario");
  if (!seed || !requested) {
    return fail<Scenario>(invalid("scenario: bad header"));
  }
  scenario.seed = seed.value();
  scenario.requested_actions = requested.value();
  if (const auto transform_it = document.find("second_pass_transform");
      transform_it != document.end()) {
    if (!transform_it->is_string()) {
      return fail<Scenario>(invalid("scenario: bad second-pass transform"));
    }
    const auto transform = transform_from(transform_it->get<std::string>());
    if (!transform) {
      return fail<Scenario>(invalid("scenario: unknown second-pass transform"));
    }
    scenario.second_pass_transform = transform.value();
  }
  if (const auto leak_it = document.find("synthetic_drain_leak");
      leak_it != document.end()) {
    if (!leak_it->is_boolean()) {
      return fail<Scenario>(invalid("scenario: bad synthetic drain leak"));
    }
    scenario.synthetic_drain_leak = leak_it->get<bool>();
  }
  const auto episodes_it = document.find("episodes");
  if (episodes_it == document.end() || !episodes_it->is_array()) {
    return fail<Scenario>(invalid("scenario: missing episodes"));
  }
  for (const Json &entry : *episodes_it) {
    if (!entry.is_object()) {
      return fail<Scenario>(invalid("scenario: bad episode"));
    }
    Episode episode;
    const auto actions_it = entry.find("actions");
    const auto faults_it = entry.find("faults");
    const auto eos_it = entry.find("eos");
    if (actions_it == entry.end() || !actions_it->is_array() ||
        faults_it == entry.end() || !faults_it->is_array() ||
        eos_it == entry.end()) {
      return fail<Scenario>(invalid("scenario: bad episode fields"));
    }
    for (const Json &action : *actions_it) {
      auto decoded = action_from_json(action, "scenario.action");
      if (!decoded) {
        return fail<Scenario>(decoded.error());
      }
      episode.actions.push_back(std::move(decoded).value());
    }
    for (const Json &fault : *faults_it) {
      auto decoded = fault_from_json(fault, "scenario.fault");
      if (!decoded) {
        return fail<Scenario>(decoded.error());
      }
      episode.faults.push_back(decoded.value());
    }
    if (!eos_it->is_null()) {
      if (!eos_it->is_number_integer() && !eos_it->is_number_unsigned()) {
        return fail<Scenario>(invalid("scenario: bad eos"));
      }
      episode.eos = static_cast<TokenId>(eos_it->get<std::int64_t>());
    }
    scenario.episodes.push_back(std::move(episode));
  }
  const auto injections_it = document.find("injections");
  if (injections_it == document.end() || !injections_it->is_array()) {
    return fail<Scenario>(invalid("scenario: missing injections"));
  }
  for (const Json &entry : *injections_it) {
    if (!entry.is_object()) {
      return fail<Scenario>(invalid("scenario: bad injection"));
    }
    auto arrival = get_u64(entry, "arrival_id", "scenario.injection");
    const auto kind_it = entry.find("kind");
    if (!arrival || kind_it == entry.end() || !kind_it->is_string()) {
      return fail<Scenario>(invalid("scenario: bad injection fields"));
    }
    Injection injection;
    injection.arrival_id = arrival.value();
    const std::string kind = kind_it->get<std::string>();
    if (kind == "illegal_reclaim") {
      injection.kind = InjectionKind::illegal_reclaim;
    } else if (kind == "duplicate_terminal") {
      injection.kind = InjectionKind::duplicate_terminal;
    } else {
      return fail<Scenario>(invalid("scenario: unknown injection kind"));
    }
    scenario.injections.push_back(injection);
  }
  return ok(std::move(scenario));
}

namespace {

std::uint64_t episode_seed(std::uint64_t seed, std::uint32_t index) {
  std::uint64_t z =
      seed + 0x9e3779b97f4a7c15ULL * (static_cast<std::uint64_t>(index) + 1);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

struct PlannedRequest {
  std::uint64_t id = 0;
  std::uint32_t prompt = 0;
  std::uint32_t max_new = 0;
  std::uint32_t mode = 0;
  std::uint32_t tail = 0;
  std::uint64_t deadline_delay = 0;
  std::uint64_t completion_tick = 0;
  std::vector<std::pair<Tick, Tick>> windows;
  std::vector<std::uint64_t> emit_ticks;
};

Result<std::vector<std::uint64_t>>
planned_step_ticks(const Profile &profile, std::uint32_t prompt,
                   std::uint32_t max_new, Tick start,
                   std::vector<std::pair<Tick, Tick>> &windows,
                   std::vector<std::uint64_t> &emit_ticks) {
  const std::uint32_t query_limit = profile.query_limit;
  Tick tick = start;
  std::uint32_t prior = 0;
  std::uint32_t history = prompt;
  std::uint32_t emitted = 0;
  std::uint32_t steps = 0;
  std::vector<std::uint64_t> ready_ticks;
  while (emitted < max_new) {
    if (++steps > 64) {
      return fail<std::vector<std::uint64_t>>(
          invalid("generator: request step bound exceeded"));
    }
    if (prior >= history) {
      return fail<std::vector<std::uint64_t>>(
          invalid("generator: request produced no progress"));
    }
    const std::uint32_t remaining = history - prior;
    const std::uint32_t query = std::min(remaining, query_limit);
    auto cost = mock::cost_ns(profile.costs, mock::Shape{query, prior, 1});
    if (!cost) {
      return fail<std::vector<std::uint64_t>>(cost.error());
    }
    auto ready = mock::add_ticks(tick, cost.value());
    if (!ready) {
      return fail<std::vector<std::uint64_t>>(
          invalid("generator: readiness overflow"));
    }
    windows.emplace_back(tick, ready.value());
    const bool emit = prior + query == history;
    ready_ticks.push_back(ready.value());
    if (emit) {
      emit_ticks.push_back(ready.value());
      history += 1;
      ++emitted;
    }
    prior += query;
    tick = ready.value();
  }
  return ok(std::move(ready_ticks));
}

Result<Episode> fixed_episode(const Profile &profile, std::uint32_t index) {
  Episode episode;
  const auto add = [&episode](Tick tick, mock::Action action) {
    episode.actions.push_back(schedule(tick, std::move(action)));
  };
  const auto ready_after = [&profile](Tick start, std::uint32_t query,
                                      std::uint32_t prior) -> Result<Tick> {
    auto cost = mock::cost_ns(profile.costs, mock::Shape{query, prior, 1});
    if (!cost) {
      return fail<Tick>(cost.error());
    }
    return mock::add_ticks(start, cost.value());
  };
  switch (index) {
  case 0: {
    // Short successful request with explicit stop.
    auto ready = ready_after(0, 2, 0);
    if (!ready) {
      return fail<Episode>(ready.error());
    }
    add(0, mock::ArrivalAction{1, 2, 1, 0, false});
    add(ready.value() + 50, mock::ShutdownAction{});
    return ok(std::move(episode));
  }
  case 1: {
    // Cancellation during flight, stop while the cancelled lease is pending;
    // the scheduled fence resolves it without a second terminal.
    auto ready = ready_after(0, 2, 0);
    if (!ready) {
      return fail<Episode>(ready.error());
    }
    add(0, mock::ArrivalAction{1, 2, 2, 0, false});
    add(5, mock::CancelAction{0, 0, false, 1});
    add(10, mock::ShutdownAction{});
    add(20, mock::ReaderPollAction{0, 0, 1});
    return ok(std::move(episode));
  }
  case 2: {
    // Scripted delayed readiness through repeated pending polls.
    episode.faults.push_back(mock::FaultRule{mock::CommandKey{0, 0},
                                             mock::Phase::submit,
                                             mock::Fault::delayed_ready, true});
    auto ready = ready_after(0, 2, 0);
    if (!ready) {
      return fail<Episode>(ready.error());
    }
    add(0, mock::ArrivalAction{1, 2, 1, 0, false});
    add(ready.value() + 100, mock::ShutdownAction{});
    return ok(std::move(episode));
  }
  case 3: {
    // Pressure frontier: chunked prefill, first output, fenced preemption and
    // recovery from retained history.
    add(0, mock::ArrivalAction{1, 5, 2, 0, true});
    auto step1 = ready_after(0, 2, 0);
    if (!step1) {
      return fail<Episode>(step1.error());
    }
    auto step2 = ready_after(step1.value(), 2, 2);
    if (!step2) {
      return fail<Episode>(step2.error());
    }
    auto step3 = ready_after(step2.value(), 1, 4);
    if (!step3) {
      return fail<Episode>(step3.error());
    }
    const Tick first_output = step3.value();
    add(first_output, mock::PressureAction{95});
    add(first_output + 7, mock::ReaderPollAction{0, 0, 1});
    const Tick resume = first_output + (first_output >= 67 ? 67 : 1);
    add(resume, mock::PressureAction{50});
    add(resume + 60, mock::ReaderPollAction{0, 0, 1});
    return ok(std::move(episode));
  }
  case 4: {
    // Fatal device loss containment with verified teardown.
    episode.faults.push_back(mock::FaultRule{mock::CommandKey{0, 0},
                                             mock::Phase::submit,
                                             mock::Fault::device_lost, true});
    auto ready = ready_after(0, 2, 0);
    if (!ready) {
      return fail<Episode>(ready.error());
    }
    add(0, mock::ArrivalAction{1, 2, 1, 0, false});
    add(ready.value() + 60, mock::ShutdownAction{});
    return ok(std::move(episode));
  }
  case 5: {
    // Saturated slot table: five simultaneous arrivals against four request
    // slots, so the fifth submit is rejected with a typed capacity error.
    for (std::uint64_t id = 1; id <= 5; ++id) {
      add(0, mock::ArrivalAction{id, 2, 1, 0, false});
    }
    add(3000, mock::ShutdownAction{});
    return ok(std::move(episode));
  }
  default:
    return fail<Episode>(invalid("generator: unknown fixed episode"));
  }
}

Result<Episode> wave_episode(const Profile &profile, std::uint64_t seed,
                             std::uint32_t episode_index) {
  Episode episode;
  Rng rng(episode_seed(seed, episode_index));
  const std::uint32_t max_new_cap =
      std::min<std::uint32_t>(3, profile.max_new_tokens);
  constexpr std::uint32_t kWaves = 96;
  constexpr std::uint32_t kPollsPerStep = 1;
  std::uint64_t next_arrival = 1;
  Tick wave_tick = 0;
  const auto add = [&episode](Tick tick, mock::Action action) {
    episode.actions.push_back(schedule(tick, std::move(action)));
  };
  for (std::uint32_t wave = 0; wave < kWaves; ++wave) {
    // One command in flight at a time keeps the statically planned poll and
    // readiness ticks aligned with the single-worker execution timeline.
    const std::uint32_t concurrency = 1;
    std::vector<PlannedRequest> requests;
    std::vector<std::vector<std::uint64_t>> ready_ticks;
    std::uint64_t total_duration = 0;
    for (std::uint32_t slot = 0; slot < concurrency; ++slot) {
      PlannedRequest request;
      request.id = next_arrival++;
      request.prompt =
          1 + rng.bounded(std::max<std::uint32_t>(
                  1, std::min<std::uint32_t>(profile.max_prompt_tokens, 2)));
      request.max_new = 1 + rng.bounded(max_new_cap);
      request.mode = rng.bounded(8);
      // Keep cancellation and stale-cancel modes (2 and 6) and the deadline
      // mode (4); map the redundant early-cancel/detach/duplicate modes to the
      // full-completion mode so a majority of seeded inputs execute rather
      // than being skipped after an early terminal.
      if (request.mode == 1 || request.mode == 3 || request.mode == 5) {
        request.mode = 0;
      }
      request.tail = rng.bounded(4);
      std::vector<std::pair<Tick, Tick>> windows;
      std::vector<std::uint64_t> emits;
      auto ticks = planned_step_ticks(profile, request.prompt, request.max_new,
                                      wave_tick, windows, emits);
      if (!ticks) {
        return fail<Episode>(ticks.error());
      }
      const std::uint64_t first_ready =
          windows.empty() ? static_cast<std::uint64_t>(wave_tick)
                          : windows.front().second;
      if (request.mode == 4) {
        const std::uint64_t span =
            first_ready > wave_tick + 1 ? first_ready - wave_tick - 1 : 1;
        request.deadline_delay = std::max<std::uint64_t>(1, span / 2);
      }
      request.completion_tick =
          ticks.value().empty() ? wave_tick : ticks.value().back();
      request.windows = std::move(windows);
      request.emit_ticks = emits;
      total_duration +=
          request.completion_tick >= wave_tick
              ? request.completion_tick - static_cast<std::uint64_t>(wave_tick)
              : 0;
      requests.push_back(request);
      ready_ticks.push_back(std::move(ticks).value());
    }
    for (const PlannedRequest &request : requests) {
      add(wave_tick,
          mock::ArrivalAction{request.id, request.prompt, request.max_new,
                              request.deadline_delay, false});
    }
    for (std::size_t index = 0; index < requests.size(); ++index) {
      const PlannedRequest &request = requests[index];
      const auto &ticks = ready_ticks[index];
      for (std::size_t step = 0; step < request.windows.size(); ++step) {
        const Tick accept = request.windows[step].first;
        const Tick ready = request.windows[step].second;
        const Tick span = ready > accept ? ready - accept : 1;
        for (std::uint32_t poll = 1; poll <= kPollsPerStep; ++poll) {
          Tick tick = accept + (span * poll) / (kPollsPerStep + 1);
          if (tick <= accept) {
            tick = accept + 1;
          }
          if (tick >= ready) {
            tick = ready - 1;
          }
          add(tick, mock::ReaderPollAction{0, 0, request.id});
        }
        add(ready + 1, mock::ReaderPollAction{0, 0, request.id});
        if (step + 1 == request.windows.size()) {
          add(ready + 2, mock::ReaderPollAction{0, 0, request.id});
        }
      }
      (void)ticks;
      const Tick duration =
          request.completion_tick > wave_tick
              ? request.completion_tick - static_cast<std::uint64_t>(wave_tick)
              : 1;
      const Tick first_emit = request.emit_ticks.empty()
                                  ? request.completion_tick
                                  : request.emit_ticks.front();
      switch (request.mode) {
      case 1:
        add(wave_tick + 1 + (duration / 2),
            mock::CancelAction{0, 0, false, request.id});
        break;
      case 2:
        add(first_emit + 1, mock::CancelAction{0, 0, false, request.id});
        break;
      case 3:
        add(wave_tick + 1 + (duration / 3),
            mock::CancelAction{0, 0, true, request.id});
        break;
      case 5:
        add(wave_tick + 1 + (duration / 4),
            mock::CancelAction{0, 0, false, request.id});
        add(wave_tick + 2 + (duration / 4),
            mock::CancelAction{0, 0, false, request.id});
        break;
      case 6:
        add(request.completion_tick + 10,
            mock::CancelAction{0, 0, false, request.id});
        break;
      default:
        break;
      }
    }
    const Tick wave_end = wave_tick + total_duration + 300;
    if (wave_end <= wave_tick) {
      return fail<Episode>(invalid("generator: wave tick overflow"));
    }
    for (const PlannedRequest &request : requests) {
      if (wave_end > 1) {
        add(wave_end - 1, mock::ReaderPollAction{0, 0, request.id});
      }
    }
    wave_tick = wave_end;
  }
  return ok(std::move(episode));
}

Result<Episode> make_episode(const Profile &profile, std::uint64_t seed,
                             std::uint32_t index) {
  if (index < 6) {
    return fixed_episode(profile, index);
  }
  return wave_episode(profile, seed, index - 6);
}

std::string encode_episode_input(const Episode &episode) {
  Json entry = Json::object();
  Json actions = Json::array();
  for (const ScheduledAction &action : episode.actions) {
    actions.push_back(action_to_json(action));
  }
  entry["actions"] = std::move(actions);
  Json faults = Json::array();
  for (const mock::FaultRule &rule : episode.faults) {
    faults.push_back(fault_to_json(rule));
  }
  entry["faults"] = std::move(faults);
  entry["eos"] = episode.eos ? Json(*episode.eos) : Json(nullptr);
  return canonical_json(entry);
}

bool write_text_file(const std::string &path, const std::string &text) {
  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  if (!output) {
    return false;
  }
  output.write(text.data(), static_cast<std::streamsize>(text.size()));
  return static_cast<bool>(output);
}

void append_digest(Sha256 &hash, std::string_view value) {
  hash.update(std::span<const std::uint8_t>(
      reinterpret_cast<const std::uint8_t *>(value.data()), value.size()));
  constexpr std::uint8_t kNewline = '\n';
  hash.update(std::span<const std::uint8_t>(&kNewline, 1));
}

Result<void> write_failure_fixture_file(const std::string &path,
                                        const Scenario &scenario,
                                        const FailureSignature &signature) {
  auto encoded = encode_fixture(scenario, signature);
  if (!encoded) {
    return fail<void>(encoded.error());
  }
  if (!write_text_file(path, encoded.value() + "\n")) {
    return fail<void>(
        Error(StatusCode::io_error, "generator: cannot write failure fixture"));
  }
  return ok();
}

struct PassOutcome {
  Scenario scenario;
  std::vector<std::string> episode_inputs;
  std::vector<std::string> episode_trace_digests;
  std::vector<std::string> trace_paths;
  std::vector<RunSummary> summaries;
  std::string combined_digest;
  std::uint64_t eligible = 0;
  std::uint64_t rejected = 0;
  std::uint64_t skipped = 0;
  std::uint64_t empty_polls = 0;
  std::uint64_t attempts = 0;
  std::uint64_t generated = 0;
  std::uint64_t dropped = 0;
  std::uint64_t violations = 0;
  std::uint64_t fault_hits = 0;
  std::uint64_t stale = 0;
  std::uint64_t reordered = 0;
  Coverage coverage;
  bool ok = true;
  FailureSignature failure;
  std::uint32_t failure_episode = 0;
  std::string detail;
};

Result<PassOutcome> run_pass(const Profile &profile, std::uint64_t seed,
                             std::size_t target, const std::string &dir,
                             const std::string &label,
                             SecondPassTransform transform,
                             std::uint32_t transform_from_episode,
                             bool synthetic_drain_leak) {
  PassOutcome outcome;
  outcome.scenario.profile = profile;
  outcome.scenario.seed = seed;
  outcome.scenario.requested_actions = target;
  outcome.scenario.generator_version = kGeneratorVersion;
  Sha256 trace_hash;
  bool any = false;
  constexpr std::uint32_t kMaxEpisodes = 4096;
  for (std::uint32_t index = 0; index < kMaxEpisodes; ++index) {
    auto generated = make_episode(profile, seed, index);
    if (!generated) {
      return fail<PassOutcome>(generated.error());
    }
    Episode episode = std::move(generated).value();
    const std::string input_json = encode_episode_input(episode);
    const std::string input_path =
        dir + "/" + label + "-ep" + std::to_string(index) + ".input.json";
    if (!write_text_file(input_path, input_json + "\n")) {
      return fail<PassOutcome>(Error(
          StatusCode::io_error, "generator: cannot persist episode input"));
    }
    Episode executed = index >= transform_from_episode
                           ? apply_second_pass_transform(episode, transform)
                           : episode;
    const std::string trace_path =
        dir + "/" + label + "-ep" + std::to_string(index) + ".jsonl";
    JsonlSink sink(trace_path);
    RunOptions options;
    options.faults = episode.faults;
    options.eos = episode.eos;
    options.synthetic_drain_leak = synthetic_drain_leak;
    auto summary = run(profile, executed.actions, sink, options);
    const bool closed = sink.close().has_value();
    outcome.scenario.episodes.push_back(episode);
    outcome.episode_inputs.push_back(input_json);
    outcome.trace_paths.push_back(trace_path);
    if (!summary || !closed) {
      outcome.ok = false;
      outcome.failure_episode = index;
      outcome.detail = !summary ? std::string("episode run failed: ") +
                                      std::string(summary.error().context())
                                : "trace close failed";
      break;
    }
    const RunSummary value = summary.value();
    outcome.summaries.push_back(value);
    // Count the failed episode's accounting before breaking out of the pass:
    // an invariant violation detected at full drain still represents executed
    // input work and must report its violation instead of zero.
    outcome.eligible += value.input_executed;
    outcome.rejected += value.input_rejected;
    outcome.skipped += value.input_skipped;
    outcome.empty_polls += value.input_empty_polls;
    outcome.attempts += value.input_attempts;
    outcome.generated += value.generated_events;
    outcome.dropped += value.dropped;
    outcome.violations += value.violations;
    outcome.fault_hits += value.fault_hits;
    outcome.stale += value.stale_timers;
    outcome.reordered += value.reordered_events;
    outcome.coverage.submit += value.submits;
    outcome.coverage.reserve += value.reserves;
    outcome.coverage.preempt += value.preempts;
    outcome.coverage.complete += value.completes;
    outcome.coverage.fail += value.failures;
    outcome.coverage.reclaim += value.reclaims;
    outcome.coverage.cancel += value.cancels;
    outcome.coverage.stop += value.stops;
    outcome.coverage.reordered += value.reordered_events;
    outcome.coverage.stale += value.stale_timers;
    for (const mock::FaultRule &rule : episode.faults) {
      if (rule.phase == mock::Phase::submit &&
          rule.fault == mock::Fault::delayed_ready && value.fault_hits > 0) {
        ++outcome.coverage.delayed_faults;
      }
    }
    if (!value.ok || value.violations != 0 || value.dropped != 0) {
      outcome.ok = false;
      outcome.failure_episode = index;
      outcome.detail = "invariant violation or dropped row";
      if (value.first_violation) {
        outcome.failure.code = value.first_violation->code;
        if (value.first_violation->seq == 0) {
          // End-only (drain) violations have no offending row: represent the
          // explicit drain phase and map the logical request when one is named.
          outcome.failure.phase = "drain";
          std::uint64_t request = value.first_violation->request;
          for (const auto &[arrival, ordinal] : value.arrival_ordinals) {
            if (ordinal == request && request != 0) {
              outcome.failure.target_arrival = arrival;
              break;
            }
          }
        } else {
          std::error_code ignored;
          const auto size = std::filesystem::file_size(trace_path, ignored);
          std::string text;
          if (!ignored && size < (1U << 24)) {
            std::ifstream input(trace_path, std::ios::binary);
            std::ostringstream buffer;
            buffer << input.rdbuf();
            text = buffer.str();
          }
          auto rows = parse_jsonl(text);
          if (rows && value.first_violation->seq > 0 &&
              value.first_violation->seq <= rows.value().size()) {
            const Transition &row = rows.value()[static_cast<std::size_t>(
                value.first_violation->seq - 1)];
            outcome.failure.phase = std::string(phase_for_kind(row.kind));
            std::uint64_t request =
                row.request != 0 ? row.request : value.first_violation->request;
            for (const auto &[arrival, ordinal] : value.arrival_ordinals) {
              if (ordinal == request) {
                outcome.failure.target_arrival = arrival;
                break;
              }
            }
          }
        }
      }
      break;
    }
    outcome.episode_trace_digests.push_back(sink.digest());
    append_digest(trace_hash, sink.digest());
    any = true;
    if (outcome.eligible >= target) {
      break;
    }
  }
  if (any) {
    const auto digest = trace_hash.finish();
    outcome.combined_digest = hex_encode(digest);
  }
  if (outcome.ok && outcome.eligible < target) {
    outcome.ok = false;
    outcome.detail = "stalled before reaching the eligible action floor";
  }
  return ok(std::move(outcome));
}

std::string combined_input_digest(const PassOutcome &outcome) {
  Sha256 hash;
  for (const std::string &input : outcome.episode_inputs) {
    append_digest(hash, input);
  }
  const auto digest = hash.finish();
  return hex_encode(digest);
}

bool inputs_equal(const PassOutcome &left, const PassOutcome &right) {
  return left.episode_inputs == right.episode_inputs;
}

std::set<std::uint64_t> prefix_serials(const RunSummary &summary,
                                       std::size_t row_index) {
  std::set<std::uint64_t> serials;
  std::size_t count = summary.dispatched_input_serials.size();
  if (row_index < summary.row_input_prefix.size()) {
    count = summary.row_input_prefix[row_index];
  }
  for (std::size_t index = 0;
       index < count && index < summary.dispatched_input_serials.size();
       ++index) {
    serials.insert(summary.dispatched_input_serials[index]);
  }
  return serials;
}

Episode trim_episode(const Episode &source,
                     const std::set<std::uint64_t> &keep_serials) {
  Episode trimmed = source;
  trimmed.actions.clear();
  for (std::size_t index = 0; index < source.actions.size(); ++index) {
    if (keep_serials.count(index + 1) != 0) {
      trimmed.actions.push_back(source.actions[index]);
    }
  }
  return trimmed;
}

} // namespace

Result<Scenario> generate(const Profile &profile, std::uint64_t seed,
                          std::size_t count) {
  if (count < 64) {
    return fail<Scenario>(
        invalid("generator: scenario action count below minimum"));
  }
  Scenario scenario;
  scenario.profile = profile;
  scenario.seed = seed;
  scenario.requested_actions = count;
  scenario.generator_version = kGeneratorVersion;
  std::size_t total = 0;
  for (std::uint32_t index = 0; total < count; ++index) {
    if (index >= 4096) {
      return fail<Scenario>(invalid("generator: episode bound exceeded"));
    }
    auto generated = make_episode(profile, seed, index);
    if (!generated) {
      return fail<Scenario>(generated.error());
    }
    total += generated.value().actions.size();
    scenario.episodes.push_back(std::move(generated).value());
  }
  return ok(std::move(scenario));
}

Result<CampaignResult> run_campaign(const Profile &profile,
                                    std::span<const std::uint64_t> seeds,
                                    std::size_t actions_per_seed,
                                    const std::string &temp_dir,
                                    const CampaignOptions &options) {
  CampaignResult result;
  std::filesystem::create_directories(temp_dir);
  for (const std::uint64_t seed : seeds) {
    SeedResult seed_result;
    seed_result.seed = seed;
    auto pass1 =
        run_pass(profile, seed, actions_per_seed, temp_dir, "pass1",
                 SecondPassTransform::none, 0, options.synthetic_drain_leak);
    auto pass2 = run_pass(profile, seed, actions_per_seed, temp_dir, "pass2",
                          options.second_pass_transform,
                          options.second_pass_from_episode,
                          options.synthetic_drain_leak);
    if (!pass1 || !pass2) {
      return fail<CampaignResult>(!pass1 ? pass1.error() : pass2.error());
    }
    const PassOutcome &first = pass1.value();
    const PassOutcome &second = pass2.value();
    seed_result.input_digest = combined_input_digest(first);
    seed_result.input_digest_second = combined_input_digest(second);
    seed_result.trace_digest = first.combined_digest;
    seed_result.trace_digest_second = second.combined_digest;
    seed_result.inputs_equal =
        inputs_equal(first, second) &&
        seed_result.input_digest == seed_result.input_digest_second;
    seed_result.traces_equal =
        first.episode_trace_digests == second.episode_trace_digests &&
        !first.combined_digest.empty() &&
        first.combined_digest == second.combined_digest;
    seed_result.executed_actions = first.eligible;
    seed_result.second_pass_actions = second.eligible;
    seed_result.attempts = first.attempts;
    seed_result.rejected = first.rejected;
    seed_result.skipped = first.skipped;
    seed_result.empty_polls = first.empty_polls;
    seed_result.generated_events = first.generated;
    seed_result.episodes = first.scenario.episodes.size();
    seed_result.dropped = first.dropped + second.dropped;
    seed_result.violations = first.violations + second.violations;
    seed_result.coverage = first.coverage;

    bool preserved = false;
    Scenario failure_scenario = first.scenario;
    failure_scenario.second_pass_transform = options.second_pass_transform;
    failure_scenario.synthetic_drain_leak = options.synthetic_drain_leak;
    failure_scenario.injections.clear();
    FailureSignature failure;
    std::string detail;
    std::size_t failing_episode = 0;
    bool have_failing_episode = false;
    std::set<std::uint64_t> keep_serials;
    bool prefix_known = false;
    if (!first.ok) {
      failure = first.failure;
      detail = first.detail;
      failing_episode = first.failure_episode;
      have_failing_episode = true;
      if (failing_episode < first.summaries.size() &&
          first.summaries[failing_episode].first_violation &&
          first.summaries[failing_episode].first_violation->seq > 0) {
        keep_serials = prefix_serials(
            first.summaries[failing_episode],
            static_cast<std::size_t>(
                first.summaries[failing_episode].first_violation->seq - 1));
        prefix_known = true;
      }
      preserved = true;
    } else if (!second.ok) {
      failure = second.failure;
      detail = second.detail;
      failing_episode = second.failure_episode;
      have_failing_episode = true;
      if (failing_episode < second.summaries.size() &&
          second.summaries[failing_episode].first_violation &&
          second.summaries[failing_episode].first_violation->seq > 0) {
        keep_serials = prefix_serials(
            second.summaries[failing_episode],
            static_cast<std::size_t>(
                second.summaries[failing_episode].first_violation->seq - 1));
        prefix_known = true;
      }
      preserved = true;
    } else if (!seed_result.inputs_equal) {
      detail = "input regeneration mismatch";
      preserved = true;
      failure.differing_field = "input";
    } else if (!seed_result.traces_equal) {
      // Identify the first differing episode, row sequence and field.
      std::size_t episode_index = 0;
      while (episode_index < first.episode_trace_digests.size() &&
             episode_index < second.episode_trace_digests.size() &&
             first.episode_trace_digests[episode_index] ==
                 second.episode_trace_digests[episode_index]) {
        ++episode_index;
      }
      detail = "trace divergence";
      failure.differing_field = "row";
      failing_episode = episode_index;
      have_failing_episode = true;
      if (episode_index < first.trace_paths.size() &&
          episode_index < second.trace_paths.size()) {
        auto read_rows = [](const std::string &path) {
          std::ifstream input(path, std::ios::binary);
          std::ostringstream buffer;
          buffer << input.rdbuf();
          return parse_jsonl(buffer.str());
        };
        auto rows_a = read_rows(first.trace_paths[episode_index]);
        auto rows_b = read_rows(second.trace_paths[episode_index]);
        if (rows_a && rows_b) {
          const RowMismatch mismatch =
              compare_traces(rows_a.value(), rows_b.value());
          if (!mismatch.equal) {
            failure.differing_field = mismatch.field;
            const RunSummary *summary_a = episode_index < first.summaries.size()
                                              ? &first.summaries[episode_index]
                                              : nullptr;
            const RunSummary *summary_b =
                episode_index < second.summaries.size()
                    ? &second.summaries[episode_index]
                    : nullptr;
            if (summary_a != nullptr) {
              keep_serials = prefix_serials(*summary_a, mismatch.index);
              prefix_known = true;
            }
            if (summary_b != nullptr) {
              const std::set<std::uint64_t> extra =
                  prefix_serials(*summary_b, mismatch.index);
              keep_serials.insert(extra.begin(), extra.end());
              prefix_known = true;
            }
            if (mismatch.index < rows_a.value().size()) {
              const Transition &row = rows_a.value()[mismatch.index];
              failure.phase = std::string(phase_for_kind(row.kind));
              if (summary_a != nullptr) {
                for (const auto &[arrival, ordinal] :
                     summary_a->arrival_ordinals) {
                  if (ordinal == row.request) {
                    failure.target_arrival = arrival;
                    break;
                  }
                }
              }
            }
          }
        }
      }
      preserved = true;
    }
    if (preserved) {
      seed_result.ok = false;
      if (have_failing_episode &&
          failing_episode < failure_scenario.episodes.size()) {
        Episode trimmed = failure_scenario.episodes[failing_episode];
        if (prefix_known) {
          trimmed = trim_episode(trimmed, keep_serials);
        }
        failure_scenario.episodes.clear();
        failure_scenario.episodes.push_back(std::move(trimmed));
      } else if (have_failing_episode) {
        failure_scenario.episodes.resize(std::min<std::size_t>(
            failure_scenario.episodes.size(), failing_episode + 1));
      }
      result.failure = failure;
      result.failure_scenario = failure_scenario;
      result.failure_detail = detail;
      const std::string fixture_path = temp_dir + "/failure.json";
      auto written =
          write_failure_fixture_file(fixture_path, failure_scenario, failure);
      if (!written) {
        return fail<CampaignResult>(written.error());
      }
      const auto fixture_text = read_text_file(fixture_path);
      if (!fixture_text) {
        return fail<CampaignResult>(
            Error(StatusCode::io_error,
                  "generator: cannot read back failure fixture"));
      }
      auto decoded = decode_fixture(fixture_text.value(), profile);
      if (!decoded) {
        return fail<CampaignResult>(decoded.error());
      }
      if (!(decoded.value().second == failure)) {
        return fail<CampaignResult>(
            invalid("generator: failure fixture signature mismatch"));
      }
      auto expected = encode_scenario(failure_scenario);
      auto actual = encode_scenario(decoded.value().first);
      if (!expected || !actual || expected.value() != actual.value()) {
        return fail<CampaignResult>(
            invalid("generator: failure fixture did not round-trip"));
      }
      result.failure_fixture = fixture_path;
      result.failure_preserved = true;
      if (have_failing_episode) {
        // Keep only the failing episode's inputs and both comparison traces.
        std::error_code ignored;
        for (std::size_t index = 0; index < first.trace_paths.size(); ++index) {
          if (index != failing_episode) {
            std::filesystem::remove(first.trace_paths[index], ignored);
          }
        }
        for (std::size_t index = 0; index < second.trace_paths.size();
             ++index) {
          if (index != failing_episode) {
            std::filesystem::remove(second.trace_paths[index], ignored);
          }
        }
        const std::size_t episode_count = std::max(
            first.scenario.episodes.size(), second.scenario.episodes.size());
        for (std::size_t index = 0; index < episode_count; ++index) {
          if (index == failing_episode) {
            continue;
          }
          const std::string suffix =
              "-ep" + std::to_string(index) + ".input.json";
          std::filesystem::remove(temp_dir + "/pass1" + suffix, ignored);
          std::filesystem::remove(temp_dir + "/pass2" + suffix, ignored);
        }
      }
      result.seeds.push_back(seed_result);
      break;
    }
    seed_result.ok = seed_result.inputs_equal && seed_result.traces_equal &&
                     seed_result.violations == 0 && seed_result.dropped == 0 &&
                     seed_result.executed_actions >= actions_per_seed;
    result.distinct_actions += seed_result.executed_actions;
    result.coverage.add(seed_result.coverage);
    result.seeds.push_back(seed_result);
    if (!seed_result.ok) {
      result.failure_detail = "seed below eligible action floor";
      break;
    }
    // Passing episodes: keep only digests and counters.
    std::error_code ignored;
    for (const std::string &path : first.trace_paths) {
      std::filesystem::remove(path, ignored);
    }
    for (const std::string &path : second.trace_paths) {
      std::filesystem::remove(path, ignored);
    }
    for (std::uint32_t index = 0; index < first.scenario.episodes.size();
         ++index) {
      const std::string suffix = "-ep" + std::to_string(index) + ".input.json";
      std::filesystem::remove(temp_dir + "/pass1" + suffix, ignored);
      std::filesystem::remove(temp_dir + "/pass2" + suffix, ignored);
    }
  }
  result.qualifies = qualifies(result.distinct_actions);
  result.ok = result.qualifies && coverage_complete(result.coverage) &&
              result.failure_detail.empty() &&
              result.seeds.size() == seeds.size();
  for (const SeedResult &seed : result.seeds) {
    result.ok = result.ok && seed.ok;
  }
  return ok(std::move(result));
}

} // namespace edgellm::replay
