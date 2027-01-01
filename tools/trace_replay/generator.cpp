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

using edgellm::Json;

[[nodiscard]] Error invalid(std::string context) {
  return Error(StatusCode::invalid_argument, std::move(context));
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

std::uint32_t prefill_chunks(std::uint32_t prompt_len, std::uint32_t query) {
  return (prompt_len + query - 1) / query;
}

} // namespace

std::string code_text(Code code) { return std::string(code_name(code)); }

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

Result<std::string> encode_scenario(const Scenario &scenario) {
  Json document = Json::object();
  document["generator_version"] = scenario.generator_version;
  document["seed"] = scenario.seed;
  document["requested_actions"] = scenario.requested_actions;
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
  return ok(canonical_json(document));
}

Result<Scenario> decode_scenario(std::string_view text,
                                 const Profile &profile) {
  auto parsed = parse_bounded_json(text, Limits{});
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
  Rng rng(seed);

  const auto add_action = [](std::vector<ScheduledAction> &actions, Tick tick,
                             mock::Action action) {
    actions.push_back(schedule(tick, std::move(action)));
  };

  // Fixed coverage episodes: scripted delayed fault, pressure frontier with
  // preemption and retained-history recovery, fatal device loss containment
  // and stop during flight.
  {
    Episode episode;
    episode.faults.push_back(mock::FaultRule{mock::CommandKey{0, 0},
                                             mock::Phase::submit,
                                             mock::Fault::delayed_ready, true});
    add_action(episode.actions, 0, mock::ArrivalAction{1, 2, 1, 0, false});
    for (const Tick tick : {145ULL, 146ULL, 147ULL, 148ULL, 149ULL}) {
      add_action(episode.actions, tick, mock::DeviceReadyAction{1, 1, 1});
    }
    add_action(episode.actions, 160, mock::ReaderPollAction{0, 0, 1});
    add_action(episode.actions, 200, mock::CancelAction{0, 0, false, 1});
    add_action(episode.actions, 210, mock::ShutdownAction{});
    scenario.episodes.push_back(std::move(episode));
  }
  {
    Episode episode;
    add_action(episode.actions, 0, mock::ArrivalAction{1, 5, 2, 0, true});
    add_action(episode.actions, 145, mock::DeviceReadyAction{1, 1, 1});
    add_action(episode.actions, 296, mock::DeviceReadyAction{1, 1, 1});
    add_action(episode.actions, 433, mock::PressureAction{95});
    add_action(episode.actions, 433, mock::DeviceReadyAction{1, 1, 1});
    add_action(episode.actions, 440, mock::ReaderPollAction{1, 0, 0});
    add_action(episode.actions, 500, mock::PressureAction{50});
    add_action(episode.actions, 645, mock::DeviceReadyAction{1, 1, 1});
    add_action(episode.actions, 796, mock::DeviceReadyAction{1, 1, 1});
    add_action(episode.actions, 953, mock::DeviceReadyAction{1, 1, 1});
    add_action(episode.actions, 960, mock::ReaderPollAction{0, 0, 1});
    add_action(episode.actions, 1000, mock::ShutdownAction{});
    scenario.episodes.push_back(std::move(episode));
  }
  {
    Episode episode;
    episode.faults.push_back(mock::FaultRule{mock::CommandKey{0, 0},
                                             mock::Phase::submit,
                                             mock::Fault::device_lost, true});
    add_action(episode.actions, 0, mock::ArrivalAction{1, 2, 1, 0, false});
    add_action(episode.actions, 145, mock::DeviceReadyAction{1, 1, 1});
    add_action(episode.actions, 200, mock::ShutdownAction{});
    scenario.episodes.push_back(std::move(episode));
  }
  {
    // Successful short request: guarantees submit, reserve, complete,
    // reclaim and stop coverage for every seed.
    Episode episode;
    add_action(episode.actions, 0, mock::ArrivalAction{1, 2, 1, 0, false});
    add_action(episode.actions, 145, mock::DeviceReadyAction{1, 1, 1});
    add_action(episode.actions, 200, mock::ShutdownAction{});
    scenario.episodes.push_back(std::move(episode));
  }
  {
    // Cancellation during flight, then stop while the cancelled lease is
    // still pending; the fence resolves it without a second terminal.
    Episode episode;
    add_action(episode.actions, 0, mock::ArrivalAction{1, 2, 2, 0, false});
    add_action(episode.actions, 5, mock::CancelAction{0, 0, false, 1});
    add_action(episode.actions, 10, mock::ShutdownAction{});
    add_action(episode.actions, 20, mock::DeviceReadyAction{1, 1, 1});
    add_action(episode.actions, 30, mock::ReaderPollAction{0, 0, 1});
    scenario.episodes.push_back(std::move(episode));
  }
  std::size_t special_total = 0;
  for (const Episode &episode : scenario.episodes) {
    special_total += episode.actions.size();
  }
  if (special_total + 1 > count) {
    return fail<Scenario>(invalid("generator: count below fixed episodes"));
  }

  Episode main;
  std::uint64_t next_arrival = 1;
  std::uint64_t first_arrival = 0;
  Tick wave_tick = 0;
  const std::uint32_t query = profile.query_limit;
  const std::uint32_t max_new_cap =
      std::min<std::uint32_t>(4, profile.max_new_tokens);
  constexpr std::size_t kMaxWaves = 48;
  for (std::size_t wave = 0; wave < kMaxWaves; ++wave) {
    const std::size_t used = special_total + main.actions.size() + 1;
    if (used + 40 > count) {
      break;
    }
    std::vector<ScheduledAction> wave_actions;
    const std::uint32_t concurrency = 1 + rng.bounded(2);
    struct Planned {
      std::uint64_t id = 0;
      std::uint32_t prompt = 0;
      std::uint32_t max_new = 0;
      std::uint32_t chunks = 0;
      std::uint32_t steps = 0;
      std::uint32_t mode = 0;
      bool drain = true;
      std::uint64_t deadline_delay = 0;
      std::uint32_t tail_draw = 0;
    };
    std::vector<Planned> planned;
    std::uint32_t total_steps = 0;
    for (std::uint32_t index = 0; index < concurrency; ++index) {
      Planned request;
      request.id = next_arrival++;
      request.prompt =
          1 +
          rng.bounded(std::max<std::uint32_t>(1, profile.max_prompt_tokens));
      request.max_new = 1 + rng.bounded(max_new_cap);
      request.chunks = prefill_chunks(request.prompt, query);
      request.steps = request.chunks + request.max_new - 1;
      request.mode = rng.bounded(8);
      request.drain = rng.bounded(4) != 0;
      request.tail_draw = rng.bounded(3);
      if (request.mode == 4) {
        request.deadline_delay = 40 * (1 + rng.bounded(3));
      }
      total_steps += request.steps;
      planned.push_back(request);
    }
    for (const Planned &request : planned) {
      if (first_arrival == 0) {
        first_arrival = request.id;
      }
      wave_actions.push_back(schedule(
          wave_tick,
          mock::ArrivalAction{request.id, request.prompt, request.max_new,
                              request.deadline_delay, false}));
    }
    const std::uint32_t pending_slots = total_steps + 2;
    for (std::uint32_t slot = 1; slot <= pending_slots; ++slot) {
      const Tick tick = wave_tick + 40ULL * slot;
      wave_actions.push_back(schedule(tick, mock::DeviceReadyAction{1, 1, 1}));
      for (const Planned &request : planned) {
        if (request.drain) {
          wave_actions.push_back(
              schedule(tick, mock::ReaderPollAction{0, 0, request.id}));
        }
      }
    }
    for (const Planned &request : planned) {
      const Tick first_cancel = wave_tick + 40ULL * (1 + request.tail_draw);
      switch (request.mode) {
      case 1:
        wave_actions.push_back(schedule(
            first_cancel, mock::CancelAction{0, 0, false, request.id}));
        break;
      case 2:
        wave_actions.push_back(
            schedule(wave_tick + 40ULL * (request.chunks + 1),
                     mock::CancelAction{0, 0, false, request.id}));
        break;
      case 3:
        wave_actions.push_back(
            schedule(first_cancel, mock::CancelAction{0, 0, true, request.id}));
        break;
      case 5:
        wave_actions.push_back(schedule(
            first_cancel, mock::CancelAction{0, 0, false, request.id}));
        wave_actions.push_back(schedule(
            first_cancel + 1, mock::CancelAction{0, 0, false, request.id}));
        break;
      case 6:
        wave_actions.push_back(
            schedule(wave_tick + 40ULL * (pending_slots + 1),
                     mock::CancelAction{0, 0, false, request.id}));
        break;
      default:
        break;
      }
    }
    const std::size_t used_now = special_total + main.actions.size();
    if (used_now + wave_actions.size() + 1 > count) {
      break;
    }
    for (ScheduledAction &action : wave_actions) {
      main.actions.push_back(std::move(action));
    }
    wave_tick += 40ULL * (pending_slots + 3);
  }

  // Pad the remainder with explicit consumer-side controls on a completed
  // logical arrival: stale deadlines, stale cancellations and reader polls.
  const std::size_t main_with_shutdown =
      special_total + main.actions.size() + 1;
  std::size_t pad = count > main_with_shutdown ? count - main_with_shutdown : 0;
  const std::uint64_t stale_id = first_arrival != 0 ? first_arrival : 1;
  Tick pad_tick = wave_tick + 10;
  for (std::size_t index = 0; index < pad; ++index) {
    const Tick tick = pad_tick + index;
    switch (index % 3) {
    case 0:
      main.actions.push_back(
          schedule(tick, mock::CancelAction{0, 0, false, stale_id}));
      break;
    case 1:
      main.actions.push_back(
          schedule(tick, mock::DeadlineAction{0, 0, stale_id}));
      break;
    default:
      main.actions.push_back(
          schedule(tick, mock::ReaderPollAction{0, 0, stale_id}));
      break;
    }
  }
  main.actions.push_back(schedule(pad_tick + pad + 10, mock::ShutdownAction{}));
  scenario.episodes.push_back(std::move(main));
  return ok(std::move(scenario));
}

Result<CampaignResult> run_campaign(const Profile &profile,
                                    std::span<const std::uint64_t> seeds,
                                    std::size_t actions_per_seed,
                                    const std::string &temp_dir) {
  CampaignResult result;
  std::filesystem::create_directories(temp_dir);
  for (const std::uint64_t seed : seeds) {
    SeedResult seed_result;
    seed_result.seed = seed;
    auto first = generate(profile, seed, actions_per_seed);
    auto second = generate(profile, seed, actions_per_seed);
    if (!first || !second) {
      return fail<CampaignResult>(!first ? first.error() : second.error());
    }
    auto first_bytes = encode_scenario(first.value());
    auto second_bytes = encode_scenario(second.value());
    if (!first_bytes || !second_bytes) {
      return fail<CampaignResult>(!first_bytes ? first_bytes.error()
                                               : second_bytes.error());
    }
    seed_result.input_digest = sha256_hex(first_bytes.value());
    seed_result.input_digest_second = sha256_hex(second_bytes.value());
    seed_result.inputs_equal =
        seed_result.input_digest == seed_result.input_digest_second &&
        first_bytes.value() == second_bytes.value();
    if (!seed_result.inputs_equal) {
      seed_result.ok = false;
      result.failure_detail = "input regeneration mismatch";
      result.seeds.push_back(seed_result);
      break;
    }
    std::string trace_digest = "seed";
    std::string trace_digest_second = "seed";
    bool pass_ok = true;
    for (int pass = 0; pass < 2 && pass_ok; ++pass) {
      const Scenario &scenario = pass == 0 ? first.value() : second.value();
      std::string pass_digest;
      for (std::size_t index = 0; index < scenario.episodes.size(); ++index) {
        const Episode &episode = scenario.episodes[index];
        RunOptions options;
        options.faults = episode.faults;
        options.eos = episode.eos;
        const std::string path = temp_dir + "/seed-" + std::to_string(seed) +
                                 "-pass-" + std::to_string(pass) + "-episode-" +
                                 std::to_string(index) + ".jsonl";
        JsonlSink sink(path);
        auto summary = run(profile, episode.actions, sink, options);
        if (!summary) {
          result.failure_detail = "episode run failed";
          pass_ok = false;
          break;
        }
        if (!sink.close()) {
          result.failure_detail = "trace close failed";
          pass_ok = false;
          break;
        }
        const RunSummary &value = summary.value();
        if (pass == 0) {
          seed_result.executed_actions += value.input_executed;
          seed_result.dropped += value.dropped;
          seed_result.violations += value.violations;
          seed_result.coverage.submit += value.submits;
          seed_result.coverage.reserve += value.reserves;
          seed_result.coverage.preempt += value.preempts;
          seed_result.coverage.complete += value.completes;
          seed_result.coverage.fail += value.failures;
          seed_result.coverage.reclaim += value.reclaims;
          seed_result.coverage.cancel += value.cancels;
          seed_result.coverage.stop += value.stops;
          seed_result.coverage.reordered += value.reordered_events;
          seed_result.coverage.stale += value.stale_timers;
          for (const mock::FaultRule &rule : episode.faults) {
            if (rule.phase == mock::Phase::submit &&
                rule.fault == mock::Fault::delayed_ready &&
                value.fault_hits > 0) {
              ++seed_result.coverage.delayed_faults;
            }
          }
        } else {
          seed_result.second_pass_actions += value.input_executed;
        }
        if (!value.ok || value.violations != 0 || value.dropped != 0) {
          result.failure_detail = "invariant violation or dropped row";
          pass_ok = false;
          break;
        }
        pass_digest += sink.digest();
        pass_digest += ";";
      }
      if (!pass_ok) {
        break;
      }
      if (pass == 0) {
        trace_digest = sha256_hex(pass_digest);
      } else {
        trace_digest_second = sha256_hex(pass_digest);
      }
    }
    for (std::size_t index = 0; index < first.value().episodes.size();
         ++index) {
      for (int pass = 0; pass < 2; ++pass) {
        const std::string path = temp_dir + "/seed-" + std::to_string(seed) +
                                 "-pass-" + std::to_string(pass) + "-episode-" +
                                 std::to_string(index) + ".jsonl";
        std::error_code ignored;
        std::filesystem::remove(path, ignored);
      }
    }
    seed_result.trace_digest = trace_digest;
    seed_result.trace_digest_second = trace_digest_second;
    seed_result.traces_equal =
        trace_digest == trace_digest_second && !trace_digest.empty();
    seed_result.ok = pass_ok && seed_result.traces_equal &&
                     seed_result.violations == 0 && seed_result.dropped == 0 &&
                     seed_result.executed_actions >= actions_per_seed;
    result.distinct_actions += seed_result.executed_actions;
    result.coverage.add(seed_result.coverage);
    result.seeds.push_back(seed_result);
    if (!seed_result.ok) {
      if (result.failure_detail.empty()) {
        result.failure_detail = seed_result.traces_equal
                                    ? "seed below action floor"
                                    : "trace divergence";
      }
      break;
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
