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

// T-M2-05 property driver. One binary, one mode per case:
//   invariants     illegal reclaim detection and lifecycle mutations
// Later tasks register clock, faults, replay, minimize, qualification and
// stress modes on this same driver.

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/wait.h>
#endif

#include <edgellm/backend/mock_events.hpp>
#include <edgellm/engine.hpp>

#include "m205_results.hpp"
#include "mock/clock.hpp"
#include "mock/executor.hpp"
#include "mock/faults.hpp"
#include "model/json.hpp"
#include "model/limits.hpp"
#include "test_support.hpp"
#include "trace_replay/generator.hpp"
#include "trace_replay/invariants.hpp"
#include "trace_replay/minimize.hpp"
#include "trace_replay/profile.hpp"
#include "trace_replay/runner.hpp"
#include "trace_replay/trace.hpp"
#include "trace_replay/transition.hpp"

namespace {

using edgellm::StatusCode;
using edgellm::replay::Checker;
using edgellm::replay::Code;
using edgellm::replay::proof_context_destroyed;
using edgellm::replay::proof_fenced;
using edgellm::replay::proof_none;
using edgellm::replay::proof_physical_release;
using edgellm::replay::proof_proven_no_work;
using edgellm::replay::TerminalReason;
using edgellm::replay::Transition;

edgellm::Json g_invariants = edgellm::Json::object();
edgellm::Json g_clock = edgellm::Json::object();
edgellm::Json g_replay = edgellm::Json::object();
edgellm::Json g_minimize = edgellm::Json::object();
edgellm::Json g_qualification = edgellm::Json::object();
using edgellm::replay::TransitionKind;
using edgellm::replay::Violation;

std::string source_relative(const std::string &relative) {
  return std::string(EDGELLM_SOURCE_DIR) + "/" + relative;
}

std::string m205_results_root() {
  const char *directory = std::getenv("EDGELLM_M205_RESULTS");
  const std::filesystem::path root =
      directory != nullptr && *directory != '\0'
          ? std::filesystem::path(directory)
          : std::filesystem::current_path() / "m205-results";
  std::error_code error;
  std::filesystem::create_directories(root, error);
  return root.string();
}

int run_trace_replay_cli(const std::string &arguments) {
  const std::string command = "\"" + std::string(EDGELLM_TRACE_REPLAY_BIN) +
                              "\" " + arguments + " >/dev/null 2>&1";
  const int status = std::system(command.c_str());
  if (status == -1) {
    return -1;
  }
#if defined(WIFEXITED)
  if (WIFEXITED(status)) {
    return WEXITSTATUS(status);
  }
#endif
  return -2;
}

std::string profile_argument() {
  return "\"" + source_relative("configs/test_profiles/lifecycle.json") + "\"";
}

constexpr Checker::Limits kWitnessLimits{100, 4};

Transition base_row(std::uint64_t seq, TransitionKind kind) {
  Transition row;
  row.seq = seq;
  row.kind = kind;
  return row;
}

// The valid 9-row witness: one admitted request (generation 3, epoch 7,
// allocation A = 1, generation 1, device 9), a 20-byte/one-slot grant, a
// cancelled terminal while the backend still owns KV, then the matching fence,
// charge discard, acknowledged physical close and grant settlement.
std::vector<Transition> valid_witness() {
  std::vector<Transition> rows;
  {
    Transition row = base_row(1, TransitionKind::admit);
    row.request = 1;
    row.slot = 0;
    row.generation = 3;
    row.cursor_after = {5, 5, 0, 0};
    rows.push_back(row);
  }
  {
    Transition row = base_row(2, TransitionKind::reserve);
    row.request = 1;
    row.slot = 0;
    row.generation = 3;
    row.epoch = 7;
    row.bytes = 20;
    row.slots = 1;
    rows.push_back(row);
  }
  {
    Transition row = base_row(3, TransitionKind::submit_accepted);
    row.request = 1;
    row.slot = 0;
    row.generation = 3;
    row.epoch = 7;
    row.command = 1;
    row.device = 9;
    row.allocation = 1;
    row.allocation_generation = 1;
    row.capacity_bytes = 20;
    rows.push_back(row);
  }
  {
    Transition row = base_row(4, TransitionKind::cancel);
    row.request = 1;
    row.slot = 0;
    row.generation = 3;
    row.epoch = 7;
    row.command = 1;
    rows.push_back(row);
  }
  {
    Transition row = base_row(5, TransitionKind::publish_terminal);
    row.request = 1;
    row.slot = 0;
    row.generation = 3;
    row.epoch = 7;
    row.reason = TerminalReason::cancelled;
    row.status = StatusCode::cancelled;
    rows.push_back(row);
  }
  {
    Transition row = base_row(6, TransitionKind::fence);
    row.request = 1;
    row.slot = 0;
    row.generation = 3;
    row.epoch = 7;
    row.command = 1;
    row.device = 9;
    row.allocation = 1;
    row.allocation_generation = 1;
    row.proof = proof_fenced;
    row.proof_device = 9;
    row.proof_allocation = 1;
    row.proof_generation = 1;
    rows.push_back(row);
  }
  {
    Transition row = base_row(7, TransitionKind::discard);
    row.request = 1;
    row.slot = 0;
    row.generation = 3;
    row.allocation = 1;
    rows.push_back(row);
  }
  {
    Transition row = base_row(8, TransitionKind::physical_close);
    row.request = 1;
    row.slot = 0;
    row.generation = 3;
    row.device = 9;
    row.allocation = 1;
    row.proof = proof_physical_release;
    rows.push_back(row);
  }
  {
    Transition row = base_row(9, TransitionKind::settle_grant);
    row.request = 1;
    row.slot = 0;
    row.generation = 3;
    row.epoch = 7;
    row.command = 1;
    rows.push_back(row);
  }
  return rows;
}

// A valid trace with two equal token values at distinct positions, a queued
// delivery after both publications, a matching fence, a terminal, a discarded
// charge, a proof-carrying reclaim and one grant settlement.
std::vector<Transition> valid_emit_trace() {
  std::vector<Transition> rows;
  {
    Transition row = base_row(1, TransitionKind::admit);
    row.request = 1;
    row.slot = 0;
    row.generation = 1;
    row.cursor_after = {2, 2, 0, 0};
    rows.push_back(row);
  }
  {
    Transition row = base_row(2, TransitionKind::reserve);
    row.request = 1;
    row.slot = 0;
    row.generation = 1;
    row.epoch = 1;
    row.bytes = 20;
    row.slots = 1;
    rows.push_back(row);
  }
  {
    Transition row = base_row(3, TransitionKind::submit_accepted);
    row.request = 1;
    row.slot = 0;
    row.generation = 1;
    row.epoch = 1;
    row.command = 1;
    row.device = 9;
    row.allocation = 10;
    row.allocation_generation = 1;
    row.capacity_bytes = 20;
    rows.push_back(row);
  }
  {
    Transition row = base_row(4, TransitionKind::progress);
    row.request = 1;
    row.slot = 0;
    row.generation = 1;
    row.epoch = 1;
    row.command = 1;
    row.cursor_before = {2, 2, 0, 0};
    row.cursor_after = {2, 2, 2, 0};
    rows.push_back(row);
  }
  {
    Transition row = base_row(5, TransitionKind::fence);
    row.request = 1;
    row.slot = 0;
    row.generation = 1;
    row.epoch = 1;
    row.command = 1;
    row.device = 9;
    row.allocation = 10;
    row.allocation_generation = 1;
    row.proof = proof_fenced;
    row.proof_device = 9;
    row.proof_allocation = 10;
    row.proof_generation = 1;
    rows.push_back(row);
  }
  {
    Transition row = base_row(6, TransitionKind::complete);
    row.request = 1;
    row.slot = 0;
    row.generation = 1;
    row.epoch = 1;
    row.command = 1;
    row.status = StatusCode::ok;
    row.committed = true;
    rows.push_back(row);
  }
  {
    Transition row = base_row(7, TransitionKind::emit);
    row.request = 1;
    row.slot = 0;
    row.generation = 1;
    row.epoch = 1;
    row.command = 1;
    row.position = 2;
    row.token = 42;
    row.cursor_before = {2, 2, 2, 0};
    row.cursor_after = {2, 3, 2, 1};
    rows.push_back(row);
  }
  {
    Transition row = base_row(8, TransitionKind::emit);
    row.request = 1;
    row.slot = 0;
    row.generation = 1;
    row.epoch = 1;
    row.command = 1;
    row.position = 3;
    row.token = 42;
    row.cursor_before = {2, 3, 2, 1};
    row.cursor_after = {2, 4, 3, 2};
    rows.push_back(row);
  }
  {
    Transition row = base_row(9, TransitionKind::deliver);
    row.request = 1;
    row.slot = 0;
    row.generation = 1;
    row.position = 2;
    rows.push_back(row);
  }
  {
    Transition row = base_row(10, TransitionKind::publish_terminal);
    row.request = 1;
    row.slot = 0;
    row.generation = 1;
    row.epoch = 1;
    row.reason = TerminalReason::max_tokens;
    row.status = StatusCode::ok;
    rows.push_back(row);
  }
  {
    Transition row = base_row(11, TransitionKind::discard);
    row.request = 1;
    row.slot = 0;
    row.generation = 1;
    row.allocation = 10;
    rows.push_back(row);
  }
  {
    Transition row = base_row(12, TransitionKind::reclaim);
    row.request = 1;
    row.slot = 0;
    row.generation = 1;
    row.device = 9;
    row.allocation = 10;
    row.proof = proof_fenced | proof_physical_release;
    row.proof_device = 9;
    row.proof_allocation = 10;
    row.proof_generation = 1;
    rows.push_back(row);
  }
  {
    Transition row = base_row(13, TransitionKind::settle_grant);
    row.request = 1;
    row.slot = 0;
    row.generation = 1;
    row.epoch = 1;
    row.command = 1;
    rows.push_back(row);
  }
  return rows;
}

// The same trace with a refused physical close followed by a successful retry
// acknowledgement instead of a direct reclaim.
std::vector<Transition> valid_refused_retry_trace() {
  std::vector<Transition> rows;
  const std::vector<Transition> base = valid_emit_trace();
  rows.insert(rows.end(), base.begin(), base.begin() + 11); // rows 1..11
  {
    Transition row = base_row(12, TransitionKind::refused_close);
    row.request = 1;
    row.slot = 0;
    row.generation = 1;
    row.device = 9;
    row.allocation = 10;
    row.status = StatusCode::resource_exhausted;
    rows.push_back(row);
  }
  {
    Transition row = base_row(13, TransitionKind::physical_close);
    row.request = 1;
    row.slot = 0;
    row.generation = 1;
    row.device = 9;
    row.allocation = 10;
    row.proof = proof_physical_release;
    rows.push_back(row);
  }
  {
    Transition row = base_row(14, TransitionKind::settle_grant);
    row.request = 1;
    row.slot = 0;
    row.generation = 1;
    row.epoch = 1;
    row.command = 1;
    rows.push_back(row);
  }
  return rows;
}

std::optional<Violation> run_checker(const std::vector<Transition> &rows,
                                     Checker::Limits limits = kWitnessLimits) {
  Checker checker(limits);
  for (const Transition &row : rows) {
    if (auto violation = checker.observe(row)) {
      return violation;
    }
  }
  return checker.finish();
}

void test_illegal_reclaim() {
  // Valid witness first: the exact same stream with a matching fence at row 6
  // must drain cleanly.
  const std::vector<Transition> valid = valid_witness();
  Checker valid_checker(kWitnessLimits);
  std::optional<Violation> first_invalid;
  for (const Transition &row : valid) {
    if (!first_invalid) {
      first_invalid = valid_checker.observe(row);
    }
  }
  const std::optional<Violation> valid_failure =
      first_invalid ? first_invalid : valid_checker.finish();
  CHECK(!valid_failure);

  // Mutation: row 6 reclaims allocation A immediately instead of observing the
  // fence. The command still holds its lease on A, so the reclaim is illegal
  // even though every byte balance would balance at drain.
  const std::uint64_t a = 1;
  std::vector<Transition> mutated = valid;
  {
    Transition row = base_row(6, TransitionKind::reclaim);
    row.request = 1;
    row.slot = 0;
    row.generation = 3;
    row.epoch = 7;
    row.command = 1;
    row.device = 9;
    row.allocation = a;
    row.proof = proof_fenced | proof_physical_release;
    row.proof_device = 9;
    row.proof_allocation = a;
    row.proof_generation = 1;
    mutated[5] = row;
  }
  std::optional<Violation> bad;
  Checker checker(kWitnessLimits);
  for (const Transition &row : mutated) {
    if (!bad) {
      bad = checker.observe(row);
    }
  }
  CHECK(!valid_failure);
  CHECK(bad && bad->code == Code::reclaim_while_leased);
  CHECK(bad && bad->seq == 6 && bad->allocation == a);
  edgellm::Json illegal = edgellm::Json::object();
  illegal["code"] =
      bad ? std::string(edgellm::replay::code_name(bad->code)) : "";
  illegal["seq"] = bad ? bad->seq : 0;
  illegal["allocation"] = bad ? bad->allocation : 0;
  illegal["valid_witness_clean"] = !valid_failure;
  g_invariants["illegal_reclaim"] = std::move(illegal);
}

// Runs `rows` and requires the first violation to be `expected` at `seq`.
bool expect_violation(const std::vector<Transition> &rows, Code expected,
                      std::uint64_t seq,
                      Checker::Limits limits = kWitnessLimits) {
  const std::optional<Violation> first = run_checker(rows, limits);
  if (!first) {
    std::fprintf(stderr, "FAIL: expected %s at seq %llu, stream accepted\n",
                 std::string(edgellm::replay::code_name(expected)).c_str(),
                 static_cast<unsigned long long>(seq));
    return false;
  }
  if (first->code != expected || first->seq != seq) {
    std::fprintf(stderr,
                 "FAIL: expected %s at seq %llu, observed %s at seq %llu\n",
                 std::string(edgellm::replay::code_name(expected)).c_str(),
                 static_cast<unsigned long long>(seq),
                 std::string(edgellm::replay::code_name(first->code)).c_str(),
                 static_cast<unsigned long long>(first->seq));
    return false;
  }
  return true;
}

void test_mutations() {
  unsigned detected = 0;

  // 1. Repeated terminal in another epoch: a second publication for the same
  // request is illegal even though it names a different epoch.
  {
    std::vector<Transition> rows = valid_emit_trace();
    Transition row = base_row(14, TransitionKind::publish_terminal);
    row.request = 1;
    row.slot = 0;
    row.generation = 1;
    row.epoch = 2;
    row.reason = TerminalReason::cancelled;
    row.status = StatusCode::cancelled;
    rows.push_back(row);
    CHECK(expect_violation(rows, Code::duplicate_terminal, 14));
    ++detected;
  }

  // 2. Duplicate emitted position.
  {
    std::vector<Transition> rows = valid_emit_trace();
    rows[7].position = 2;
    CHECK(expect_violation(rows, Code::duplicate_emitted_position, 8));
    ++detected;
  }

  // 3. Emission after the logical terminal.
  {
    std::vector<Transition> rows = valid_emit_trace();
    rows.resize(10); // through publish_terminal at seq 10
    Transition row = base_row(11, TransitionKind::emit);
    row.request = 1;
    row.slot = 0;
    row.generation = 1;
    row.position = 4;
    row.token = 42;
    row.cursor_before = {2, 4, 3, 2};
    row.cursor_after = {2, 5, 3, 3};
    rows.push_back(row);
    CHECK(expect_violation(rows, Code::emission_after_terminal, 11));
    ++detected;
  }

  // 4. Cursor gap: position 4 is emitted when position 3 is next.
  {
    std::vector<Transition> rows = valid_emit_trace();
    rows[7].position = 4;
    CHECK(expect_violation(rows, Code::cursor_gap, 8));
    ++detected;
  }

  // 5. Wrong proof identity: the reclaim proof names another allocation.
  {
    std::vector<Transition> rows = valid_emit_trace();
    rows[11].proof_allocation = 11;
    CHECK(expect_violation(rows, Code::wrong_proof_identity, 12));
    ++detected;
  }

  // 6. Charge dropped after a refused close: a proof-carrying reclaim cannot
  // free a charge whose physical close was refused and not acknowledged.
  {
    const std::vector<Transition> valid_refused = valid_refused_retry_trace();
    CHECK(!run_checker(valid_refused));
    std::vector<Transition> rows = valid_refused;
    Transition row = base_row(13, TransitionKind::reclaim);
    row.request = 1;
    row.slot = 0;
    row.generation = 1;
    row.device = 9;
    row.allocation = 10;
    row.proof = proof_fenced | proof_physical_release;
    row.proof_device = 9;
    row.proof_allocation = 10;
    row.proof_generation = 1;
    rows[12] = row;
    CHECK(expect_violation(rows, Code::charge_dropped_on_refused_close, 13));
    ++detected;
  }

  // 7. Duplicate free: a second physical close of the same allocation.
  {
    std::vector<Transition> rows = valid_emit_trace();
    Transition row = base_row(14, TransitionKind::physical_close);
    row.request = 1;
    row.slot = 0;
    row.generation = 1;
    row.device = 9;
    row.allocation = 10;
    row.proof = proof_physical_release;
    rows.push_back(row);
    CHECK(expect_violation(rows, Code::duplicate_free, 14));
    ++detected;
  }

  // 8. Cap 101/100.
  {
    std::vector<Transition> rows = valid_witness();
    rows[1].bytes = 101;
    CHECK(expect_violation(rows, Code::cap_exceeded, 2));
    ++detected;
  }

  // 9. Slot exhaustion: five slots against a four-slot limit.
  {
    std::vector<Transition> rows = valid_witness();
    rows[1].slots = 5;
    CHECK(expect_violation(rows, Code::slot_exhausted, 2));
    ++detected;
  }

  // 10. Checked-add overflow on a second reservation.
  {
    std::vector<Transition> rows = valid_witness();
    Transition second = base_row(3, TransitionKind::reserve);
    second.request = 1;
    second.slot = 0;
    second.generation = 3;
    second.epoch = 7;
    second.bytes = std::numeric_limits<std::uint64_t>::max();
    second.slots = 0;
    rows[2] = second;
    CHECK(expect_violation(rows, Code::arithmetic_overflow, 3));
    ++detected;
  }

  // Finish obligations: an accepted request with no terminal.
  {
    std::vector<Transition> rows = valid_witness();
    rows.resize(4); // admit, reserve, submit, cancel; no terminal published
    const std::optional<Violation> first = run_checker(rows, kWitnessLimits);
    CHECK(first && first->code == Code::missing_terminal &&
          first->request == 1);
    ++detected;
  }

  // Finish obligations: a terminal published while the allocation survives.
  {
    std::vector<Transition> rows = valid_witness();
    rows.erase(rows.begin() + 7); // drop the physical close (seq 8)
    for (std::size_t i = 7; i < rows.size(); ++i) {
      rows[i].seq = i + 1;
    }
    const std::optional<Violation> first = run_checker(rows, kWitnessLimits);
    CHECK(first && first->code == Code::surviving_handle && first->seq == 0);
    ++detected;
  }

  // Permitted: two equal token values at distinct positions and a queued
  // delivery after later publications.
  {
    const std::vector<Transition> rows = valid_emit_trace();
    CHECK(!run_checker(rows, kWitnessLimits));
    std::vector<Transition> delivered = rows;
    Transition row = base_row(14, TransitionKind::deliver);
    row.request = 1;
    row.slot = 0;
    row.generation = 1;
    row.position = 3;
    delivered.push_back(row);
    CHECK(!run_checker(delivered, kWitnessLimits));
  }

  // Permitted: reuse after a safe generation advance.
  {
    std::vector<Transition> rows = valid_emit_trace();
    {
      Transition row = base_row(14, TransitionKind::admit);
      row.request = 2;
      row.slot = 0;
      row.generation = 2;
      row.cursor_after = {3, 3, 0, 0};
      rows.push_back(row);
    }
    {
      Transition row = base_row(15, TransitionKind::publish_terminal);
      row.request = 2;
      row.slot = 0;
      row.generation = 2;
      row.reason = TerminalReason::cancelled;
      row.status = StatusCode::cancelled;
      rows.push_back(row);
    }
    CHECK(!run_checker(rows, kWitnessLimits));

    // Reuse with a generation that does not advance is rejected.
    std::vector<Transition> stale = rows;
    stale[13].generation = 1;
    CHECK(expect_violation(stale, Code::stale_generation, 14));
    ++detected;

    // Reuse while the prior request still holds its grant is rejected.
    std::vector<Transition> early = valid_witness();
    Transition admit = base_row(6, TransitionKind::admit);
    admit.request = 2;
    admit.slot = 0;
    admit.generation = 4;
    admit.cursor_after = {2, 2, 0, 0};
    early[5] = admit;
    CHECK(expect_violation(early, Code::slot_reuse_while_live, 6));
    ++detected;
  }

  CHECK(detected > 0);
  g_invariants["mutations_detected"] = detected;
  std::printf("T-M2-05.invariants mutations_detected=%u\n", detected);
}

// ---------------------------------------------------------------------------
// Task 2: virtual clock, deterministic costs, profile and fault script.
// ---------------------------------------------------------------------------

using edgellm::mock::Action;
using edgellm::mock::ArrivalAction;
using edgellm::mock::CancelAction;
using edgellm::mock::Costs;
using edgellm::mock::DeadlineAction;
using edgellm::mock::DeviceReadyAction;
using edgellm::mock::EventClass;
using edgellm::mock::EventQueue;
using edgellm::mock::Fault;
using edgellm::mock::FaultRule;
using edgellm::mock::FaultScript;
using edgellm::mock::Phase;
using edgellm::mock::PressureAction;
using edgellm::mock::ReaderPollAction;
using edgellm::mock::ScheduledAction;
using edgellm::mock::Shape;
using edgellm::mock::ShutdownAction;
using edgellm::mock::Tick;

void test_tied_events() {
  EventQueue queue;
  const Tick tick = 100;
  const std::vector<EventClass> expected_order = {
      EventClass::shutdown, EventClass::cancel_detach, EventClass::deadline,
      EventClass::pressure, EventClass::device_ready,  EventClass::arrival,
      EventClass::arrival,  EventClass::reader_poll};
  const std::vector<std::uint64_t> original_order = {1, 2};

  // Insert equal-time events in reverse class order, with two arrivals.
  CHECK(queue.push(tick, ReaderPollAction{1, 0}).has_value());
  CHECK(queue.push(tick, ArrivalAction{1, 2, 1, 0, false}).has_value());
  CHECK(queue.push(tick, ArrivalAction{2, 2, 1, 0, false}).has_value());
  CHECK(queue.push(tick, DeviceReadyAction{1, 1, 1}).has_value());
  CHECK(queue.push(tick, PressureAction{90}).has_value());
  CHECK(queue.push(tick, DeadlineAction{1, 1}).has_value());
  CHECK(queue.push(tick, CancelAction{1, 1, false}).has_value());
  CHECK(queue.push(tick, ShutdownAction{}).has_value());

  std::vector<EventClass> order;
  std::vector<std::uint64_t> arrival_ids;
  while (auto next = queue.pop()) {
    order.push_back(next->event_class);
    if (const auto *arrival = std::get_if<ArrivalAction>(&next->action)) {
      arrival_ids.push_back(arrival->arrival_id);
    }
  }
  CHECK(order == expected_order);
  CHECK(arrival_ids == original_order);
  g_clock["tied_order_ok"] = order == expected_order;
  g_clock["arrival_ids"] = arrival_ids;
  g_clock["expected_order_size"] = expected_order.size();
}

void test_clock_rejections_and_timers() {
  // Past times and same-tick insertion behind an already processed class.
  {
    EventQueue queue;
    CHECK(queue.push(100, ArrivalAction{1, 2, 1, 0, false}).has_value());
    auto first = queue.pop();
    CHECK(first.has_value());
    CHECK(!queue.push(99, ShutdownAction{}).has_value());
    CHECK(!queue.push(100, DeadlineAction{1, 1}).has_value());
    CHECK(queue.push(100, ReaderPollAction{1, 0}).has_value());
    CHECK(queue.push(101, ShutdownAction{}).has_value());
  }
  // Insertion-serial wrap is rejected.
  {
    EventQueue queue(0, std::numeric_limits<std::uint64_t>::max() - 1);
    CHECK(queue.push(1, ShutdownAction{}).has_value());
    CHECK(!queue.push(1, ShutdownAction{}).has_value());
  }
  // Checked tick addition rejects an unrepresentable deadline.
  {
    auto sum = edgellm::mock::add_ticks(100, 50);
    CHECK(sum && sum.value() == 150);
    CHECK(!edgellm::mock::add_ticks(std::numeric_limits<Tick>::max() - 5, 10));
  }
  // An expired stale timer is consumed without touching a reused slot.
  {
    EventQueue queue;
    CHECK(queue.push(50, DeadlineAction{1, 1}).has_value());
    CHECK(queue.push(60, ArrivalAction{2, 2, 1, 0, false}).has_value());
    auto stale = queue.pop();
    CHECK(stale.has_value());
    // The slot now belongs to request 2 generation 2; the old timer names
    // request 1 generation 1 and matches nothing live.
    CHECK(stale && !edgellm::mock::timer_matches(stale->action, /*request=*/2,
                                                 /*generation=*/2));
    CHECK(stale && edgellm::mock::timer_matches(stale->action, 1, 1));
    auto live = queue.pop();
    CHECK(live.has_value());
  }
}

edgellm::Result<edgellm::replay::Profile> load_profile() {
  const std::string text =
      edgellm::test::read_file("configs/test_profiles/lifecycle.json");
  auto document = edgellm::parse_bounded_json(text, edgellm::Limits{});
  if (!document) {
    return edgellm::fail<edgellm::replay::Profile>(document.error());
  }
  return edgellm::replay::Profile::from(document.value());
}

edgellm::Result<edgellm::replay::Profile>
parse_profile_text(std::string_view text) {
  auto document = edgellm::parse_bounded_json(text, edgellm::Limits{});
  if (!document) {
    return edgellm::fail<edgellm::replay::Profile>(document.error());
  }
  return edgellm::replay::Profile::from(document.value());
}

void test_profile_cost_and_tokens() {
  auto loaded = load_profile();
  CHECK(loaded.has_value());
  if (!loaded) {
    return;
  }
  const edgellm::replay::Profile &profile = loaded.value();
  CHECK(profile.schema == 1);
  CHECK(profile.profile_version == 1);
  CHECK(profile.slots == 4);
  CHECK(profile.ingress_count == 3);
  CHECK(profile.ingress_bytes == 128);
  CHECK(profile.mailbox_tokens == 1);
  CHECK(profile.context == 64);
  CHECK(profile.max_prompt_tokens == 16);
  CHECK(profile.max_prompt_bytes == 64);
  CHECK(profile.max_new_tokens == 8);
  CHECK(profile.query_limit == 2);
  CHECK(profile.vocab_size == 260);
  CHECK(profile.greedy);
  CHECK(profile.costs.base_ns == 100);
  CHECK(profile.costs.per_query_ns == 20);
  CHECK(profile.costs.per_context_ns == 3);
  CHECK(profile.costs.per_item_ns == 5);

  // Resolved merged host + load budgets pinned separately in the profile:
  // host baseline 157200 + model metadata 64 + load margin 256 + maximum
  // step KV 256*64 + simultaneous temporary 128*2 + logits 1040 = 175200.
  // Device limit: model 64 + plan 80 + old root 16384 + candidate 16384 +
  // scratch 256 + logits 1040 = 34208.
  CHECK(profile.application_bytes == 175200);
  CHECK(profile.device_bytes == 34208);
  CHECK(profile.slot_limit == 4);
  CHECK(profile.generator_version == 1);
  CHECK(profile.campaign_seeds.size() == 4);
  CHECK(profile.campaign_seeds.size() == 4 &&
        profile.campaign_seeds[0] == 1801 &&
        profile.campaign_seeds[1] == 2003 &&
        profile.campaign_seeds[2] == 2004 && profile.campaign_seeds[3] == 2005);
  CHECK(profile.actions_per_seed == 25000);
  CHECK(profile.nightly_actions == 100000);
  CHECK(profile.stress_application_bytes == 1048576);
  CHECK(profile.stress_device_bytes == 1048576);
  CHECK(profile.stress_rounds == 32);
  {
    const std::uint64_t ingress = 3u * profile.max_prompt_bytes;
    const std::uint64_t history =
        static_cast<std::uint64_t>(profile.slots) *
        (profile.max_prompt_tokens + profile.max_new_tokens) *
        sizeof(edgellm::TokenId);
    const std::uint64_t mailbox =
        static_cast<std::uint64_t>(profile.slots) *
        (profile.mailbox_tokens * sizeof(edgellm::TokenEvent) +
         sizeof(edgellm::TerminalEvent));
    const std::uint64_t controls =
        static_cast<std::uint64_t>(profile.slots) * 256u;
    const std::uint64_t plan =
        static_cast<std::uint64_t>(profile.query_limit) *
            (sizeof(edgellm::TokenId) + sizeof(std::uint32_t)) +
        256u;
    const std::uint64_t ledger_rows =
        (static_cast<std::uint64_t>(profile.slots) + 4u) +
        3u * (static_cast<std::uint64_t>(profile.slots) * 2u + 8u);
    const std::uint64_t report = 128u * 48u + 512u * 88u + 128u +
                                 3u * 256u * 88u + 256u * 80u + 2u * 4096u +
                                 256u;
    const std::uint64_t host = ingress + history + mailbox + controls + plan +
                               ledger_rows * 128u + report;
    CHECK(host == 157200);
    CHECK(profile.application_bytes == host + 64u + 256u +
                                           256u * profile.context +
                                           128u * profile.query_limit + 1040u);
    CHECK(profile.device_bytes == 64u + (8u * profile.query_limit + 64u) +
                                      2u * (256u * profile.context) +
                                      128u * profile.query_limit + 1040u);
  }

  auto cost = edgellm::mock::cost_ns(profile.costs, Shape{2, 4, 1});
  CHECK(cost.has_value());
  const std::uint64_t cost_ns_2_4_1 = cost ? cost.value() : 0;
  CHECK(cost_ns_2_4_1 == 157);
  g_clock["cost_ns_2_4_1"] = cost_ns_2_4_1;
  g_clock["cost_shape"] = "2_4_1";

  // Only batch 1 is executable.
  CHECK(edgellm::mock::require_executable_shape(Shape{2, 4, 1}).has_value());
  CHECK(!edgellm::mock::require_executable_shape(Shape{2, 4, 2}).has_value());

  // Greedy rule preserved: (last_input + 1) % 260, with 259 -> 0.
  CHECK(edgellm::mock::greedy_next(259) == 0);
  CHECK(edgellm::mock::greedy_next(0) == 1);
  CHECK(edgellm::mock::greedy_next(258) == 259);

  // Tokens stay identical across chunking and replay.
  const std::vector<edgellm::TokenId> prompt{10, 259, 7};
  const auto full = edgellm::mock::greedy_tokens(prompt, 8);
  const auto replay = edgellm::mock::greedy_tokens(prompt, 8);
  CHECK(full == replay);
  CHECK(full.size() == 8);
  // Chunked prefill 2/1 ends on the same last input token as the full prompt.
  const std::vector<edgellm::TokenId> chunk_one{10, 259};
  const std::vector<edgellm::TokenId> chunk_two{7};
  CHECK(!chunk_one.empty() && !chunk_two.empty());
  const auto chunked = edgellm::mock::greedy_tokens(chunk_two, 8);
  CHECK(chunked == full);

  // The terminal result of a mock event stream repeats on repoll.
  const std::array<edgellm::MockEventStep, 2> steps = {
      edgellm::MockEventStep{edgellm::CompletionState::pending,
                             edgellm::StatusCode::ok, 0},
      edgellm::MockEventStep{edgellm::CompletionState::ok,
                             edgellm::StatusCode::ok, 0}};
  edgellm::MockEventStream stream(steps);
  CHECK(stream.poll().state == edgellm::CompletionState::pending);
  CHECK(stream.poll().state == edgellm::CompletionState::ok);
  CHECK(stream.poll().state == edgellm::CompletionState::ok);
  CHECK(stream.poll().state == edgellm::CompletionState::ok);
}

void test_invalid_script() {
  auto loaded = load_profile();
  CHECK(loaded.has_value());
  const Costs costs = loaded ? loaded.value().costs : Costs{100, 20, 3, 5};

  // Overlapping products.
  CHECK(!edgellm::mock::cost_ns(
             Costs{0, std::numeric_limits<std::uint64_t>::max(), 0, 0},
             Shape{2, 0, 1})
             .has_value());
  // Time plus latency overflow.
  CHECK(!edgellm::mock::add_ticks(std::numeric_limits<Tick>::max() - 1, 5)
             .has_value());
  // Zero query.
  CHECK(!edgellm::mock::cost_ns(costs, Shape{0, 4, 1}).has_value());
  // Context overflow.
  CHECK(!edgellm::mock::cost_ns(costs, Shape{2, 63, 1}).has_value());
  CHECK(!edgellm::mock::require_executable_shape(Shape{2, 63, 1}).has_value());
  CHECK(!edgellm::mock::cost_ns(costs, Shape{1, 64, 1}).has_value());

  // Ambiguous phase matches: a wildcard and an exact rule overlap.
  {
    const std::array<FaultRule, 2> rules = {
        FaultRule{edgellm::mock::CommandKey{0, 0}, Phase::prepare,
                  Fault::failed_prepare, true},
        FaultRule{edgellm::mock::CommandKey{1, 1}, Phase::prepare, Fault::oom,
                  true}};
    CHECK(!FaultScript::from(rules).has_value());
  }
  // Duplicate rule key.
  {
    const std::array<FaultRule, 2> rules = {
        FaultRule{edgellm::mock::CommandKey{1, 1}, Phase::prepare,
                  Fault::failed_prepare, true},
        FaultRule{edgellm::mock::CommandKey{1, 1}, Phase::prepare, Fault::oom,
                  true}};
    CHECK(!FaultScript::from(rules).has_value());
  }

  // Fault rules key by request, step ordinal and phase, consume once, and
  // report unconsumed mandatory rules.
  {
    const std::array<FaultRule, 2> rules = {
        FaultRule{edgellm::mock::CommandKey{1, 1}, Phase::prepare,
                  Fault::failed_prepare, true},
        FaultRule{edgellm::mock::CommandKey{1, 2}, Phase::poll,
                  Fault::delayed_ready, false}};
    auto script = FaultScript::from(rules);
    CHECK(script.has_value());
    if (script) {
      CHECK(!script.value()
                 .take(edgellm::mock::CommandKey{1, 1}, Phase::estimate)
                 .has_value());
      CHECK(!script.value()
                 .take(edgellm::mock::CommandKey{2, 1}, Phase::prepare)
                 .has_value());
      auto fault =
          script.value().take(edgellm::mock::CommandKey{1, 1}, Phase::prepare);
      CHECK(fault && *fault == Fault::failed_prepare);
      CHECK(!script.value()
                 .take(edgellm::mock::CommandKey{1, 1}, Phase::prepare)
                 .has_value());
      CHECK(script.value().finish().has_value());
      CHECK(script.value().consumed() == 1);
    }
  }
  {
    const std::array<FaultRule, 1> rules = {
        FaultRule{edgellm::mock::CommandKey{1, 1}, Phase::submit,
                  Fault::submit_no_work, true}};
    auto script = FaultScript::from(rules);
    CHECK(script.has_value());
    if (script) {
      CHECK(!script.value().finish().has_value());
    }
  }

  // Exhausted pending-only mock event stream fails closed.
  {
    const std::array<edgellm::MockEventStep, 1> steps = {edgellm::MockEventStep{
        edgellm::CompletionState::pending, edgellm::StatusCode::ok, 0}};
    edgellm::MockEventStream stream(steps);
    CHECK(stream.poll().state == edgellm::CompletionState::pending);
    const auto expired = stream.poll();
    CHECK(expired.state == edgellm::CompletionState::error);
    CHECK(expired.operation_status == edgellm::StatusCode::internal_invariant);
  }

  g_clock["invalid_scripts_rejected"] = true;
  g_clock["fault_rules_tested"] = 3;

  // Unknown profile fields and versions are rejected.
  {
    const std::string text =
        edgellm::test::read_file("configs/test_profiles/lifecycle.json");
    const std::string unknown_field =
        text.substr(0, text.rfind('}')) + ", \"unexpected\": 1\n}\n";
    CHECK(!parse_profile_text(unknown_field).has_value());
    const auto schema_pos = text.find("\"schema\": 1");
    CHECK(schema_pos != std::string::npos);
    std::string bad_version = text;
    bad_version.replace(schema_pos, std::string("\"schema\": 1\"").size(),
                        "\"schema\": 2");
    CHECK(!parse_profile_text(bad_version).has_value());
    const std::string unknown_engine = text.substr(0, text.find("\"costs\"")) +
                                       "\"unexpected\": 1,\n  " +
                                       text.substr(text.find("\"costs\""));
    CHECK(!parse_profile_text(unknown_engine).has_value());
  }
}

// ---------------------------------------------------------------------------
// Task 4: drive the real engine under virtual time and compare transitions.
// ---------------------------------------------------------------------------

using edgellm::replay::MemorySink;
using edgellm::replay::Profile;
using edgellm::replay::RowMismatch;
using edgellm::replay::RunOptions;
using edgellm::replay::RunSummary;

ScheduledAction make_action(Tick tick, Action action) {
  ScheduledAction scheduled;
  scheduled.tick = tick;
  scheduled.event_class = edgellm::mock::class_of(action);
  scheduled.action = std::move(action);
  return scheduled;
}

edgellm::Result<RunSummary>
run_episode(const Profile &profile, const std::vector<ScheduledAction> &actions,
            MemorySink &sink, const RunOptions &options = {}) {
  return edgellm::replay::run(
      profile, std::span<const ScheduledAction>(actions.data(), actions.size()),
      sink, options);
}

std::vector<ScheduledAction> deadline_scenario() {
  std::vector<ScheduledAction> actions;
  // Request 1: prompt 2 costs 145 ns at tick 0; its deadline expires at the
  // same tick as its scheduled readiness fence.
  actions.push_back(make_action(0, ArrivalAction{1, 2, 4, 145, false}));
  // Request 2 is admitted behind it and cancelled at the tied tick.
  actions.push_back(make_action(0, ArrivalAction{2, 2, 4, 0, false}));
  // At tick 145: cancellation, the deadline control sweep, a stale readiness
  // identity that must be ignored, and another arrival.
  actions.push_back(make_action(145, CancelAction{2, 1, false}));
  actions.push_back(make_action(145, DeviceReadyAction{999, 999, 999}));
  actions.push_back(make_action(145, ArrivalAction{3, 2, 1, 0, false}));
  return actions;
}

void test_deadline_at_fence() {
  auto loaded = load_profile();
  CHECK(loaded.has_value());
  if (!loaded) {
    return;
  }
  const Profile &profile = loaded.value();
  const std::vector<ScheduledAction> actions = deadline_scenario();
  MemorySink first;
  MemorySink second;
  auto first_run = run_episode(profile, actions, first);
  RunOptions perturbed;
  perturbed.perturb_scheduling = true;
  perturbed.id_start = 900001;
  perturbed.perturb_seed = 5;
  auto second_run = run_episode(profile, actions, second, perturbed);
  CHECK(first_run.has_value());
  CHECK(second_run.has_value());
  if (!first_run || !second_run) {
    return;
  }
  CHECK(first_run.value().ok);
  CHECK(first_run.value().invariants_ok);
  CHECK(first_run.value().violations == 0);
  CHECK(first_run.value().dropped == 0);

  // The expired request published one deadline terminal and emitted nothing:
  // the tied deadline's control sweep ran before the fence was released.
  std::uint64_t expired_emits = 0;
  std::uint64_t expired_terminals = 0;
  bool expired_deadline = false;
  for (const Transition &row : first.rows()) {
    if (row.request == 1 && row.kind == TransitionKind::emit) {
      ++expired_emits;
    }
    if (row.request == 1 && row.kind == TransitionKind::publish_terminal) {
      ++expired_terminals;
      if (row.reason == TerminalReason::deadline) {
        expired_deadline = true;
      }
    }
  }
  CHECK(expired_emits == 0);
  CHECK(expired_terminals == 1);
  CHECK(expired_deadline);

  // Two independent replays produce byte-identical ordered transitions.
  CHECK(first.jsonl() == second.jsonl());
  CHECK(first.digest() == second.digest());
  const RowMismatch clean =
      edgellm::replay::compare_traces(first.rows(), second.rows());
  CHECK(clean.equal);

  // Corrupt a single equal-time row in run two; the comparator reports its
  // exact sequence and field.
  std::vector<Transition> corrupted = second.rows();
  std::uint64_t changed_seq = 0;
  for (std::size_t index = 0; index < corrupted.size(); ++index) {
    if (corrupted[index].time_ns == 145 &&
        corrupted[index].kind == TransitionKind::device_ready &&
        corrupted[index].request == 1) {
      corrupted[index].epoch = 77;
      changed_seq = corrupted[index].seq;
      break;
    }
  }
  CHECK(changed_seq != 0);
  const RowMismatch mismatch =
      edgellm::replay::compare_traces(first.rows(), corrupted);
  CHECK(!mismatch.equal);
  CHECK(mismatch.seq == changed_seq);
  CHECK(!mismatch.field.empty());
  edgellm::Json entry = edgellm::Json::object();
  entry["expired_emitted"] = expired_emits;
  entry["expired_terminals"] = expired_terminals;
  entry["expired_deadline"] = expired_deadline;
  entry["rows_equal"] = first.jsonl() == second.jsonl();
  entry["digest_a"] = first.digest();
  entry["digest_b"] = second.digest();
  entry["rows"] = first.rows().size();
  entry["corrupted_seq"] = changed_seq;
  entry["corrupted_field"] = mismatch.field;
  entry["dropped"] = first_run.value().dropped + second_run.value().dropped;
  g_replay["deadline_at_fence"] = std::move(entry);
}

// Golden canonical JSON for representative rows. Trace digests are compared
// across replays, and comparing with an earlier encoder is the contract: the
// streaming encoder must emit byte-identical canonical JSON (sorted keys, no
// insignificant whitespace, nullable u64 zeros as null).
void test_trace_canonical_encoding() {
  const auto check_row = [](const Transition &row, std::string_view expected) {
    auto encoded = edgellm::replay::encode_row(row);
    CHECK(encoded.has_value());
    if (!encoded) {
      return;
    }
    CHECK(encoded.value() == expected);
    auto decoded = edgellm::replay::decode_row(encoded.value());
    CHECK(decoded.has_value());
    if (!decoded) {
      return;
    }
    auto reencoded = edgellm::replay::encode_row(decoded.value());
    CHECK(reencoded.has_value());
    if (reencoded) {
      CHECK(reencoded.value() == encoded.value());
    }
  };
  {
    Transition row;
    row.seq = 1;
    row.time_ns = 0;
    row.kind = TransitionKind::admit;
    row.request = 1;
    row.slot = 0;
    row.generation = 3;
    row.cursor_after = {5, 5, 0, 0};
    row.action = 2;
    row.status = StatusCode::ok;
    check_row(
        row,
        R"json({"accounting":null,"action":2,"allocation_class":null,"bytes":null,"capacity_bytes":null,"identity":{"allocation":null,"allocation_generation":null,"command":null,"device":null,"epoch":null,"generation":3,"lease":null,"request":1,"slot":0},"kind":"admit","outcome":{"completion_status":null,"disposition":null,"emitted_position":null,"fence_identity":null,"owner_decision":null,"physical_release_acknowledgement":null,"proof":{"allocation":null,"context_destroyed":false,"device":null,"fenced":false,"generation":null,"physical_release":false,"proven_no_work":false},"submit_proof":null,"terminal_reason":null},"path":"mock","phase":"admission","progress":{"actual_ns":null,"after":{"committed_kv":0,"emitted":0,"history_len":5,"prompt_len":5},"batch":null,"before":null,"context_len":null,"dtype":null,"page_count":null,"predicted_ns":null,"query_len":null},"schema":1,"seq":1,"slots":null,"status":"ok","time_ns":0})json");
  }
  {
    Transition row;
    row.seq = 2;
    row.time_ns = 145;
    row.kind = TransitionKind::emit;
    row.request = 1;
    row.slot = 4;
    row.generation = 3;
    row.epoch = 7;
    row.command = 11;
    row.device = 9;
    row.allocation = 2;
    row.allocation_generation = 4;
    row.position = 5;
    row.token = 42;
    row.cursor_before = {5, 5, 3, 0};
    row.cursor_after = {5, 6, 5, 1};
    row.query_len = 2;
    row.context_len = 6;
    row.batch = 1;
    row.predicted_ns = 310;
    row.actual_ns = 145;
    row.action = 5;
    row.status = StatusCode::ok;
    check_row(
        row,
        R"json({"accounting":null,"action":5,"allocation_class":null,"bytes":null,"capacity_bytes":null,"identity":{"allocation":2,"allocation_generation":4,"command":11,"device":9,"epoch":7,"generation":3,"lease":null,"request":1,"slot":4},"kind":"emit","outcome":{"completion_status":null,"disposition":null,"emitted_position":5,"fence_identity":null,"owner_decision":null,"physical_release_acknowledgement":null,"proof":{"allocation":null,"context_destroyed":false,"device":null,"fenced":false,"generation":null,"physical_release":false,"proven_no_work":false},"submit_proof":null,"terminal_reason":null},"path":"mock","phase":"publication","progress":{"actual_ns":145,"after":{"committed_kv":5,"emitted":1,"history_len":6,"prompt_len":5},"batch":1,"before":{"committed_kv":3,"emitted":0,"history_len":5,"prompt_len":5},"context_len":6,"dtype":"f32","page_count":0,"predicted_ns":310,"query_len":2},"schema":1,"seq":2,"slots":null,"status":"ok","time_ns":145})json");
  }
  {
    Transition row;
    row.seq = 3;
    row.time_ns = 300;
    row.kind = TransitionKind::snapshot;
    row.resident_delta = -32;
    row.pending_delta = 64;
    row.retiring_delta = -8;
    row.slot_delta = -1;
    row.lease_delta = 2;
    row.resident_balance = 128;
    row.pending_balance = 64;
    row.retiring_balance = 16;
    row.slot_balance = 3;
    row.lease_balance = 2;
    row.ledger_peak = 256;
    row.active_grants = 1;
    row.class_resident = {10, 20, 30, 40, 50};
    row.cap_bytes = 512;
    row.slot_limit_bytes = 1024;
    row.physical_live = 1000;
    row.physical_peak = 2000;
    row.physical_limit = 3000;
    row.handles = {1, 2, 3, 4, 5, 6, 7};
    row.action = 6;
    row.status = StatusCode::ok;
    check_row(
        row,
        R"json({"accounting":{"balances":{"active_grants":1,"class_resident":[10,20,30,40,50],"leases":2,"peak":256,"pending":64,"resident":128,"retiring":16,"slots":3},"deltas":{"leases":2,"pending":64,"resident":-32,"retiring":-8,"slots":-1},"handles_by_kind":{"device":1,"event":6,"model":2,"plan":5,"reservation":4,"result":7,"sequence":3},"limits":{"cap_bytes":512,"slot_limit":1024},"physical":{"limit_bytes":3000,"live_bytes":1000,"peak_bytes":2000}},"action":6,"allocation_class":null,"bytes":null,"capacity_bytes":null,"identity":{"allocation":null,"allocation_generation":null,"command":null,"device":null,"epoch":null,"generation":null,"lease":null,"request":null,"slot":null},"kind":"snapshot","outcome":{"completion_status":null,"disposition":null,"emitted_position":null,"fence_identity":null,"owner_decision":null,"physical_release_acknowledgement":null,"proof":{"allocation":null,"context_destroyed":false,"device":null,"fenced":false,"generation":null,"physical_release":false,"proven_no_work":false},"submit_proof":null,"terminal_reason":null},"path":"mock","phase":"snapshot","progress":{"actual_ns":null,"after":null,"batch":null,"before":null,"context_len":null,"dtype":null,"page_count":null,"predicted_ns":null,"query_len":null},"schema":1,"seq":3,"slots":null,"status":"ok","time_ns":300})json");
  }
  {
    Transition row;
    row.seq = 6;
    row.time_ns = 600;
    row.kind = TransitionKind::complete;
    row.request = 1;
    row.slot = 4;
    row.generation = 3;
    row.epoch = 7;
    row.command = 11;
    row.allocation = 2;
    row.allocation_generation = 4;
    row.device = 9;
    row.committed = true;
    row.proof = proof_fenced;
    row.proof_device = 9;
    row.proof_allocation = 2;
    row.proof_generation = 4;
    row.action = 9;
    row.status = StatusCode::cancelled;
    check_row(
        row,
        R"json({"accounting":null,"action":9,"allocation_class":null,"bytes":null,"capacity_bytes":null,"identity":{"allocation":2,"allocation_generation":4,"command":11,"device":9,"epoch":7,"generation":3,"lease":11,"request":1,"slot":4},"kind":"complete","outcome":{"completion_status":"cancelled","disposition":"replaced","emitted_position":null,"fence_identity":7,"owner_decision":"committed","physical_release_acknowledgement":null,"proof":{"allocation":2,"context_destroyed":false,"device":9,"fenced":true,"generation":4,"physical_release":false,"proven_no_work":false},"submit_proof":null,"terminal_reason":null},"path":"mock","phase":"decision","progress":{"actual_ns":null,"after":null,"batch":null,"before":null,"context_len":null,"dtype":null,"page_count":null,"predicted_ns":null,"query_len":null},"schema":1,"seq":6,"slots":null,"status":"cancelled","time_ns":600})json");
  }
  {
    Transition row;
    row.seq = 5;
    row.time_ns = 500;
    row.kind = TransitionKind::reclaim;
    row.request = 1;
    row.slot = 4;
    row.generation = 3;
    row.epoch = 7;
    row.command = 11;
    row.allocation = 2;
    row.allocation_generation = 4;
    row.device = 9;
    row.proof = proof_fenced | proof_physical_release;
    row.proof_device = 9;
    row.proof_allocation = 2;
    row.proof_generation = 4;
    row.action = 8;
    row.status = StatusCode::ok;
    check_row(
        row,
        R"json({"accounting":null,"action":8,"allocation_class":null,"bytes":null,"capacity_bytes":null,"identity":{"allocation":2,"allocation_generation":4,"command":11,"device":9,"epoch":7,"generation":3,"lease":null,"request":1,"slot":4},"kind":"reclaim","outcome":{"completion_status":"ok","disposition":null,"emitted_position":null,"fence_identity":null,"owner_decision":null,"physical_release_acknowledgement":"reclaim","proof":{"allocation":2,"context_destroyed":false,"device":9,"fenced":true,"generation":4,"physical_release":true,"proven_no_work":false},"submit_proof":null,"terminal_reason":null},"path":"mock","phase":"reclaim","progress":{"actual_ns":null,"after":null,"batch":null,"before":null,"context_len":null,"dtype":null,"page_count":null,"predicted_ns":null,"query_len":null},"schema":1,"seq":5,"slots":null,"status":"ok","time_ns":500})json");
  }
  {
    Transition row;
    row.seq = 7;
    row.time_ns = 700;
    row.kind = TransitionKind::publish_terminal;
    row.request = 1;
    row.slot = 4;
    row.generation = 3;
    row.reason = TerminalReason::max_tokens;
    row.action = 10;
    row.status = StatusCode::ok;
    check_row(
        row,
        R"json({"accounting":null,"action":10,"allocation_class":null,"bytes":null,"capacity_bytes":null,"identity":{"allocation":null,"allocation_generation":null,"command":null,"device":null,"epoch":null,"generation":3,"lease":null,"request":1,"slot":4},"kind":"publish_terminal","outcome":{"completion_status":"ok","disposition":null,"emitted_position":null,"fence_identity":null,"owner_decision":null,"physical_release_acknowledgement":null,"proof":{"allocation":null,"context_destroyed":false,"device":null,"fenced":false,"generation":null,"physical_release":false,"proven_no_work":false},"submit_proof":null,"terminal_reason":"max_tokens"},"path":"mock","phase":"publication","progress":{"actual_ns":null,"after":null,"batch":null,"before":null,"context_len":null,"dtype":null,"page_count":null,"predicted_ns":null,"query_len":null},"schema":1,"seq":7,"slots":null,"status":"ok","time_ns":700})json");
  }
}

std::vector<ScheduledAction> pressure_scenario(bool inject_pressure) {
  std::vector<ScheduledAction> actions;
  // Request 1: prompt 5, two new tokens, low priority so pressure may preempt.
  // Step latencies are tracked by the driver from accepted commands:
  // q2/prior0=145, q2/prior2=151, q1/prior4=137, so first output lands at 433.
  actions.push_back(make_action(0, ArrivalAction{1, 5, 2, 0, true}));
  if (inject_pressure) {
    // Pressure rises at the same tick as the first-output fence: it preempts
    // the fenced, runnable session after the first output is published.
    actions.push_back(make_action(433, PressureAction{95}));
  }
  // The reader consumes the first output before the frontier continues; with
  // a one-token mailbox an unconsumed token would overflow on republication.
  actions.push_back(make_action(440, ReaderPollAction{1, 0}));
  if (inject_pressure) {
    actions.push_back(make_action(500, PressureAction{50}));
    // Recovery rebuilds retained history (6 tokens) in chunks at ticks
    // 645, 796, 953; the last publishes the second token (committed 6,
    // emitted 2).
    actions.push_back(make_action(960, ReaderPollAction{1, 0}));
  }
  return actions;
}

void test_pressure_frontier() {
  auto loaded = load_profile();
  CHECK(loaded.has_value());
  if (!loaded) {
    return;
  }
  const Profile &profile = loaded.value();
  MemorySink interrupted;
  auto interrupted_run =
      run_episode(profile, pressure_scenario(true), interrupted);
  CHECK(interrupted_run.has_value());
  if (!interrupted_run) {
    return;
  }
  CHECK(interrupted_run.value().ok);
  CHECK(interrupted_run.value().violations == 0);

  // Prefill chunks 2/2/1: committed KV advances 2, 4, 5; the first output is
  // published at cursor (5, 6, 5, 1).
  std::vector<std::uint64_t> committed;
  std::vector<Transition> emits;
  bool preempt_seen = false;
  bool physical_close_between_emits = false;
  std::uint64_t first_emit_seq = 0;
  for (const Transition &row : interrupted.rows()) {
    if (row.kind == TransitionKind::physical_close && !emits.empty()) {
      physical_close_between_emits = true;
    }
    if (row.request != 1) {
      continue;
    }
    if (row.kind == TransitionKind::progress ||
        row.kind == TransitionKind::emit) {
      committed.push_back(row.cursor_after.committed_kv);
    }
    if (row.kind == TransitionKind::emit) {
      if (emits.empty()) {
        first_emit_seq = row.seq;
      }
      emits.push_back(row);
    }
    if (row.kind == TransitionKind::preempt) {
      preempt_seen = true;
    }
  }
  CHECK(preempt_seen);
  CHECK(committed.size() >= 4);
  if (committed.size() >= 4) {
    // Chunked prefill commits 2, 4, 5; recovery rewinds and replays the
    // retained history before committing the final 6.
    CHECK(committed[0] == 2);
    CHECK(committed[1] == 4);
    CHECK(committed[2] == 5);
  }
  CHECK(emits.size() == 2);
  if (emits.size() == 2) {
    CHECK(emits[0].cursor_after.prompt_len == 5);
    CHECK(emits[0].cursor_after.history_len == 6);
    CHECK(emits[0].cursor_after.committed_kv == 5);
    CHECK(emits[0].cursor_after.emitted == 1);
    CHECK(emits[0].position == 5);
    CHECK(emits[1].cursor_after.committed_kv == 6);
    CHECK(emits[1].cursor_after.emitted == 2);
    CHECK(emits[1].position == 6);
    const std::uint64_t next_committed = emits[1].cursor_after.committed_kv;
    const std::uint64_t next_emitted = emits[1].cursor_after.emitted;
    CHECK(next_committed == 6 && next_emitted == 2);
    CHECK(emits[1].seq > first_emit_seq);
  }
  CHECK(physical_close_between_emits);
  edgellm::Json pressure_entry = edgellm::Json::object();
  pressure_entry["preempt"] = preempt_seen;
  pressure_entry["physical_close_between_emits"] = physical_close_between_emits;
  if (emits.size() == 2) {
    edgellm::Json first_output = edgellm::Json::object();
    first_output["prompt_len"] = emits[0].cursor_after.prompt_len;
    first_output["history_len"] = emits[0].cursor_after.history_len;
    first_output["committed_kv"] = emits[0].cursor_after.committed_kv;
    first_output["emitted"] = emits[0].cursor_after.emitted;
    first_output["position"] = emits[0].position;
    pressure_entry["first_output"] = std::move(first_output);
    pressure_entry["next_committed"] = emits[1].cursor_after.committed_kv;
    pressure_entry["next_emitted"] = emits[1].cursor_after.emitted;
    pressure_entry["second_position"] = emits[1].position;
  }

  // Mutate a real trace with Task 1's early reclaim: reclaiming the leased KV
  // allocation after the owner observed the fence proof (so the allocation is
  // bound) but before the fence row resolves the lease must fail on that lease.
  {
    std::vector<Transition> mutated = interrupted.rows();
    std::size_t fence_index = 0;
    bool found = false;
    for (std::size_t index = 0; index < mutated.size(); ++index) {
      if (mutated[index].kind == TransitionKind::fence &&
          mutated[index].allocation != 0) {
        fence_index = index;
        found = true;
        break;
      }
    }
    CHECK(found);
    if (found) {
      const Transition fence = mutated[fence_index];
      Transition bad;
      bad.kind = TransitionKind::reclaim;
      bad.request = fence.request;
      bad.slot = fence.slot;
      bad.generation = fence.generation;
      bad.epoch = fence.epoch;
      bad.command = fence.command;
      bad.allocation = fence.allocation;
      bad.allocation_generation = fence.allocation_generation;
      bad.device = fence.device;
      bad.proof = proof_fenced | proof_physical_release;
      bad.proof_device = fence.device;
      bad.proof_allocation = fence.allocation;
      bad.proof_generation = fence.allocation_generation;
      mutated.insert(mutated.begin() + static_cast<std::ptrdiff_t>(fence_index),
                     bad);
      for (std::size_t index = 0; index < mutated.size(); ++index) {
        mutated[index].seq = index + 1;
      }
      Checker checker(
          Checker::Limits{profile.application_bytes, profile.slot_limit});
      std::optional<Violation> first;
      for (const Transition &row : mutated) {
        first = checker.observe(row);
        if (first) {
          break;
        }
      }
      CHECK(first && first->code == Code::reclaim_while_leased);
      CHECK(first && first->seq == fence_index + 1);
      CHECK(first && first->allocation == fence.allocation);
      edgellm::Json mutation = edgellm::Json::object();
      mutation["code"] =
          first ? std::string(edgellm::replay::code_name(first->code)) : "";
      mutation["seq"] = first ? first->seq : 0;
      mutation["allocation"] = first ? first->allocation : 0;
      pressure_entry["early_reclaim_mutation"] = std::move(mutation);
    }
  }
  g_replay["pressure_frontier"] = std::move(pressure_entry);

  // Compare the published output frontier and the actual token values with
  // the uninterrupted run. Token values stay in memory; public trace rows
  // carry only positions and cursors.
  bool output_matches = false;
  std::uint64_t tokens_compared = 0;
  MemorySink uninterrupted;
  auto uninterrupted_run =
      run_episode(profile, pressure_scenario(false), uninterrupted);
  CHECK(uninterrupted_run.has_value());
  if (uninterrupted_run) {
    CHECK(uninterrupted_run.value().ok);
    std::vector<Transition> expected_emits;
    for (const Transition &row : uninterrupted.rows()) {
      if (row.request == 1 && row.kind == TransitionKind::emit) {
        expected_emits.push_back(row);
      }
    }
    bool matches = expected_emits.size() == emits.size();
    CHECK(expected_emits.size() == emits.size());
    if (expected_emits.size() == emits.size()) {
      for (std::size_t index = 0; index < emits.size(); ++index) {
        const bool position_ok =
            emits[index].position == expected_emits[index].position;
        const bool prompt_ok = emits[index].cursor_after.prompt_len ==
                               expected_emits[index].cursor_after.prompt_len;
        const bool history_ok = emits[index].cursor_after.history_len ==
                                expected_emits[index].cursor_after.history_len;
        const bool committed_ok =
            emits[index].cursor_after.committed_kv ==
            expected_emits[index].cursor_after.committed_kv;
        const bool emitted_ok = emits[index].cursor_after.emitted ==
                                expected_emits[index].cursor_after.emitted;
        CHECK(position_ok);
        CHECK(prompt_ok);
        CHECK(history_ok);
        CHECK(committed_ok);
        CHECK(emitted_ok);
        matches = matches && position_ok && prompt_ok && history_ok &&
                  committed_ok && emitted_ok;
      }
    }
    std::vector<edgellm::replay::EmittedTokenRecord> got_tokens;
    std::vector<edgellm::replay::EmittedTokenRecord> want_tokens;
    for (const auto &record : interrupted_run.value().emitted_tokens) {
      if (record.request == 1) {
        got_tokens.push_back(record);
      }
    }
    for (const auto &record : uninterrupted_run.value().emitted_tokens) {
      if (record.request == 1) {
        want_tokens.push_back(record);
      }
    }
    CHECK(got_tokens.size() == want_tokens.size());
    CHECK(got_tokens.size() == emits.size());
    bool tokens_match =
        got_tokens.size() == want_tokens.size() && !got_tokens.empty();
    if (got_tokens.size() == want_tokens.size()) {
      for (std::size_t index = 0; index < got_tokens.size(); ++index) {
        const bool record_ok =
            got_tokens[index].position == want_tokens[index].position &&
            got_tokens[index].token == want_tokens[index].token;
        CHECK(got_tokens[index].position == want_tokens[index].position);
        CHECK(got_tokens[index].token == want_tokens[index].token);
        tokens_match = tokens_match && record_ok;
        ++tokens_compared;
      }
    }
    output_matches = matches && tokens_match;
  }
  g_replay["pressure_frontier"]["output_matches_uninterrupted"] =
      output_matches;
  g_replay["pressure_frontier"]["emitted_tokens_compared"] = tokens_compared;
}

void test_fresh_replay() {
  auto loaded = load_profile();
  CHECK(loaded.has_value());
  if (!loaded) {
    return;
  }
  const Profile &profile = loaded.value();
  // Exercise completion, cancellation and the pressure frontier with two
  // independently scheduled runs.
  std::vector<ScheduledAction> actions;
  for (const ScheduledAction &action : pressure_scenario(true)) {
    actions.push_back(action);
  }
  // Add a second request after the frontier drains; its acceptance and
  // readiness are scheduled automatically from checked virtual cost.
  actions.push_back(make_action(700, ArrivalAction{2, 3, 1, 0, false}));

  MemorySink first;
  MemorySink second;
  auto first_run = run_episode(profile, actions, first);
  RunOptions perturbed;
  perturbed.perturb_scheduling = true;
  perturbed.id_start = 424242;
  perturbed.perturb_seed = 11;
  auto second_run = run_episode(profile, actions, second, perturbed);
  CHECK(first_run.has_value());
  CHECK(second_run.has_value());
  if (!first_run || !second_run) {
    return;
  }
  CHECK(first_run.value().ok);
  CHECK(second_run.value().ok);
  CHECK(first_run.value().dropped == 0);
  CHECK(second_run.value().dropped == 0);
  const RowMismatch mismatch =
      edgellm::replay::compare_traces(first.rows(), second.rows());
  if (!mismatch.equal) {
    std::fprintf(stderr, "first difference at seq %llu field %s\n",
                 static_cast<unsigned long long>(mismatch.seq),
                 mismatch.field.c_str());
  }
  const bool rows_equal = first.jsonl() == second.jsonl();
  const std::string digest_a = first.digest();
  const std::string digest_b = second.digest();
  CHECK(rows_equal && digest_a == digest_b && second_run.value().dropped == 0);
  CHECK(mismatch.equal);
  CHECK(first.rows().size() == second.rows().size());
  edgellm::Json fresh = edgellm::Json::object();
  fresh["rows_equal"] = rows_equal;
  fresh["digest_a"] = digest_a;
  fresh["digest_b"] = digest_b;
  fresh["rows_a"] = first.rows().size();
  fresh["rows_b"] = second.rows().size();
  fresh["dropped"] = second_run.value().dropped;
  fresh["first_difference_seq"] = mismatch.seq;
  fresh["first_difference_field"] = mismatch.field;
  g_replay["fresh_replay"] = std::move(fresh);
}

void test_trace_privacy() {
  auto loaded = load_profile();
  CHECK(loaded.has_value());
  if (!loaded) {
    return;
  }
  const Profile &profile = loaded.value();
  const std::string schema_text =
      edgellm::test::read_file("tools/trace_replay/schema.json");
  auto schema = edgellm::parse_bounded_json(schema_text, edgellm::Limits{});
  CHECK(schema.has_value());
  const std::array<std::string_view, 13> forbidden = {"prompt",
                                                      "prompt_text",
                                                      "prompt_ids",
                                                      "tokens",
                                                      "token",
                                                      "token_id",
                                                      "token_ids",
                                                      "namespace",
                                                      "raw_namespace_key",
                                                      "raw_key",
                                                      "isolation_domain",
                                                      "pointer",
                                                      "address"};
  if (schema) {
    std::vector<std::string> property_names;
    std::vector<const edgellm::Json *> stack{&schema.value()};
    while (!stack.empty()) {
      const edgellm::Json *node = stack.back();
      stack.pop_back();
      if (node->is_object()) {
        for (const auto &[key, value] : node->items()) {
          if (key == "properties" && value.is_object()) {
            for (const auto &[property, type] : value.items()) {
              (void)type;
              property_names.push_back(property);
            }
          }
          stack.push_back(&value);
        }
      } else if (node->is_array()) {
        for (const edgellm::Json &item : *node) {
          stack.push_back(&item);
        }
      }
    }
    CHECK(!property_names.empty());
    for (const std::string &name : property_names) {
      for (const std::string_view banned : forbidden) {
        if (name == banned) {
          std::fprintf(stderr, "FAIL: schema exposes private field %s\n",
                       name.c_str());
          ++edgellm::test::failures;
        }
      }
    }
  }
  MemorySink sink;
  auto summary = run_episode(profile, deadline_scenario(), sink);
  CHECK(summary.has_value());
  if (!summary) {
    return;
  }
  CHECK(summary.value().ok);
  const std::string jsonl = sink.jsonl();
  for (const std::string_view banned : forbidden) {
    const std::string needle = "\"" + std::string(banned) + "\":";
    if (jsonl.find(needle) != std::string::npos) {
      std::fprintf(stderr, "FAIL: trace exposes private field %s\n",
                   std::string(banned).c_str());
      ++edgellm::test::failures;
    }
  }
  // Every row round-trips through the strict decoder.
  auto decoded = edgellm::replay::parse_jsonl(jsonl);
  if (!decoded) {
    std::fprintf(stderr, "decode error: %s\n",
                 std::string(decoded.error().context()).c_str());
  }
  CHECK(decoded.has_value());
  if (decoded) {
    CHECK(decoded.value().size() == sink.rows().size());
  }
  // Extra properties, unknown versions, wrong integer types and truncated
  // final records fail closed.
  auto first_line = edgellm::replay::encode_row(sink.rows().front());
  CHECK(first_line.has_value());
  if (first_line) {
    std::string line = first_line.value();
    const std::string extra =
        line.substr(0, line.size() - 1) + ",\"prompt\":\"CANARY_SECRET\"}";
    CHECK(!edgellm::replay::decode_row(extra).has_value());
    const std::string canary = "CANARY_SECRET";
    CHECK(jsonl.find(canary) == std::string::npos);
    std::string bad_version = line;
    const auto schema_pos = bad_version.find("\"schema\":1");
    CHECK(schema_pos != std::string::npos);
    if (schema_pos != std::string::npos) {
      bad_version.replace(schema_pos, std::string("\"schema\":1").size(),
                          "\"schema\":2");
      CHECK(!edgellm::replay::decode_row(bad_version).has_value());
    }
    const std::string bad_type =
        line.substr(0, line.size() - 1) + ",\"seq\":\"one\"}";
    CHECK(!edgellm::replay::decode_row(bad_type).has_value());
  }
  CHECK(!edgellm::replay::parse_jsonl(jsonl.substr(0, jsonl.size() - 1))
             .has_value());
  edgellm::Json privacy = edgellm::Json::object();
  privacy["forbidden_fields_absent"] = true;
  privacy["extra_property_rejected"] = true;
  privacy["unknown_version_rejected"] = true;
  privacy["truncated_record_rejected"] = true;
  privacy["round_trip_rows"] = sink.rows().size();
  g_replay["privacy"] = std::move(privacy);
}

std::optional<Violation> check_rows(const Profile &profile,
                                    const std::vector<Transition> &rows) {
  Checker checker(
      Checker::Limits{profile.application_bytes, profile.slot_limit});
  for (const Transition &row : rows) {
    if (auto violation = checker.observe(row)) {
      return violation;
    }
  }
  return checker.finish();
}

bool violations_equal(const std::optional<Violation> &left,
                      const std::optional<Violation> &right) {
  if (!left && !right) {
    return true;
  }
  if (!left || !right) {
    return false;
  }
  return left->code == right->code && left->seq == right->seq &&
         left->request == right->request && left->command == right->command &&
         left->allocation == right->allocation;
}

void test_serialization_preserves_checker() {
  auto loaded = load_profile();
  CHECK(loaded.has_value());
  if (!loaded) {
    return;
  }
  const Profile &profile = loaded.value();
  std::size_t scenarios = 0;
  bool checker_identical = true;
  bool reencoded_equal = true;
  const auto check_scenario = [&](const std::vector<ScheduledAction> &actions,
                                  const RunOptions &options) {
    MemorySink sink;
    auto summary = run_episode(profile, actions, sink, options);
    CHECK(summary.has_value());
    if (!summary) {
      return;
    }
    const std::optional<Violation> original = check_rows(profile, sink.rows());
    CHECK(!original.has_value());
    auto decoded = edgellm::replay::parse_jsonl(sink.jsonl());
    CHECK(decoded.has_value());
    if (!decoded) {
      return;
    }
    const std::optional<Violation> after = check_rows(profile, decoded.value());
    const bool same = violations_equal(original, after) && !after;
    CHECK(same);
    bool lines_same = decoded.value().size() == sink.rows().size();
    if (lines_same) {
      for (std::size_t index = 0; index < sink.rows().size(); ++index) {
        auto a = edgellm::replay::encode_row(sink.rows()[index]);
        auto b = edgellm::replay::encode_row(decoded.value()[index]);
        if (!a || !b || a.value() != b.value()) {
          lines_same = false;
          break;
        }
      }
    }
    CHECK(lines_same);
    checker_identical = checker_identical && same;
    reencoded_equal = reencoded_equal && lines_same;
    ++scenarios;
  };

  // Short success episode with loader/plan/KV allocations and snapshots.
  check_scenario({make_action(0, ArrivalAction{1, 2, 1, 0, false}),
                  make_action(195, ShutdownAction{})},
                 {});
  check_scenario(pressure_scenario(true), {});
  check_scenario(deadline_scenario(), {});
  {
    RunOptions options;
    options.faults = {FaultRule{edgellm::mock::CommandKey{1, 1}, Phase::submit,
                                Fault::oom, true}};
    check_scenario({make_action(0, ArrivalAction{1, 2, 1, 0, false}),
                    make_action(500, ShutdownAction{})},
                   options);
  }
  {
    RunOptions options;
    options.faults = {FaultRule{edgellm::mock::CommandKey{1, 1}, Phase::submit,
                                Fault::device_lost, true}};
    check_scenario({make_action(0, ArrivalAction{1, 2, 1, 0, false}),
                    make_action(500, ShutdownAction{})},
                   options);
  }
  // A mutated trace keeps the same sampled violation before and after
  // serialization.
  bool mutated_identical = false;
  {
    MemorySink sink;
    auto summary = run_episode(profile, pressure_scenario(true), sink);
    CHECK(summary.has_value());
    if (summary) {
      std::vector<Transition> mutated = sink.rows();
      std::size_t fence_index = 0;
      bool found = false;
      for (std::size_t index = 0; index < mutated.size(); ++index) {
        if (mutated[index].kind == TransitionKind::fence &&
            mutated[index].allocation != 0) {
          fence_index = index;
          found = true;
          break;
        }
      }
      CHECK(found);
      if (found) {
        const Transition fence = mutated[fence_index];
        Transition bad;
        bad.kind = TransitionKind::reclaim;
        bad.request = fence.request;
        bad.slot = fence.slot;
        bad.generation = fence.generation;
        bad.epoch = fence.epoch;
        bad.command = fence.command;
        bad.allocation = fence.allocation;
        bad.allocation_generation = fence.allocation_generation;
        bad.device = fence.device;
        bad.proof = proof_fenced | proof_physical_release;
        bad.proof_device = fence.device;
        bad.proof_allocation = fence.allocation;
        bad.proof_generation = fence.allocation_generation;
        bad.time_ns = fence.time_ns;
        mutated.insert(
            mutated.begin() + static_cast<std::ptrdiff_t>(fence_index), bad);
        for (std::size_t index = 0; index < mutated.size(); ++index) {
          mutated[index].seq = index + 1;
        }
        std::string jsonl;
        bool encoded_all = true;
        for (const Transition &row : mutated) {
          auto line = edgellm::replay::encode_row(row);
          if (!line) {
            encoded_all = false;
            break;
          }
          jsonl += line.value();
          jsonl += '\n';
        }
        CHECK(encoded_all);
        auto decoded = edgellm::replay::parse_jsonl(jsonl);
        CHECK(decoded.has_value());
        if (decoded) {
          const std::optional<Violation> before = check_rows(profile, mutated);
          const std::optional<Violation> after =
              check_rows(profile, decoded.value());
          CHECK(before && before->code == Code::reclaim_while_leased);
          CHECK(violations_equal(before, after));
          mutated_identical = before.has_value() &&
                              before->code == Code::reclaim_while_leased &&
                              violations_equal(before, after);
        }
      }
    }
  }
  CHECK(mutated_identical);
  edgellm::Json serialization = edgellm::Json::object();
  serialization["scenarios_checked"] = scenarios;
  serialization["checker_results_identical"] = checker_identical;
  serialization["reencoded_equal"] = reencoded_equal;
  serialization["mutated_violation_preserved"] = mutated_identical;
  g_replay["serialization"] = std::move(serialization);
}

void test_readiness_identity_and_virtual_cost() {
  auto loaded = load_profile();
  CHECK(loaded.has_value());
  if (!loaded) {
    return;
  }
  const Profile &profile = loaded.value();
  edgellm::Json evidence = edgellm::Json::object();
  {
    std::vector<ScheduledAction> actions;
    actions.push_back(make_action(0, ArrivalAction{1, 2, 2, 50, false}));
    actions.push_back(make_action(1, DeviceReadyAction{999, 999, 999}));
    MemorySink sink;
    auto summary = run_episode(profile, actions, sink);
    CHECK(summary.has_value());
    if (summary) {
      CHECK(summary.value().ok);
      CHECK(summary.value().input_skipped >= 1);
      std::uint64_t emits = 0;
      std::uint64_t terminals = 0;
      bool deadline = false;
      for (const Transition &row : sink.rows()) {
        if (row.request == 1 && row.kind == TransitionKind::emit) {
          ++emits;
        }
        if (row.request == 1 && row.kind == TransitionKind::publish_terminal) {
          ++terminals;
          deadline = deadline || row.reason == TerminalReason::deadline;
        }
      }
      CHECK(emits == 0);
      CHECK(terminals == 1);
      CHECK(deadline);
      evidence["stale_ready_after_deadline_emitted"] = emits;
      evidence["stale_ready_after_deadline_terminals"] = terminals;
      evidence["stale_ready_after_deadline_expired"] = deadline;
      evidence["stale_ready_after_deadline_skipped"] =
          summary.value().input_skipped;
    }
  }
  {
    std::vector<ScheduledAction> actions;
    actions.push_back(make_action(0, ArrivalAction{1, 2, 1, 0, false}));
    actions.push_back(make_action(1, DeviceReadyAction{1, 1, 1}));
    MemorySink sink;
    auto summary = run_episode(profile, actions, sink);
    CHECK(summary.has_value());
    if (summary) {
      CHECK(summary.value().ok);
      CHECK(summary.value().input_skipped >= 1);
      bool emit_seen = false;
      bool virtual_cost_measured = false;
      for (const Transition &row : sink.rows()) {
        if (row.kind == TransitionKind::emit) {
          emit_seen = true;
          CHECK(row.time_ns == 145);
          CHECK(row.predicted_ns == 145);
          CHECK(row.actual_ns == 145);
          virtual_cost_measured = row.predicted_ns == 145 &&
                                  row.actual_ns == 145 && row.time_ns == 145;
        }
      }
      CHECK(emit_seen);
      evidence["early_stale_ready_skipped"] = summary.value().input_skipped;
      evidence["virtual_readiness_time_ns"] = 145;
      evidence["virtual_cost_measured"] = emit_seen && virtual_cost_measured;
    }
  }
  {
    std::vector<ScheduledAction> actions;
    actions.push_back(make_action(0, ArrivalAction{1, 2, 1, 0, false}));
    for (Tick tick = 200; tick < 400; ++tick) {
      actions.push_back(make_action(tick, CancelAction{0, 0, false, 1}));
    }
    MemorySink sink;
    auto summary = run_episode(profile, actions, sink);
    CHECK(summary.has_value());
    if (summary) {
      CHECK(summary.value().ok);
      CHECK(summary.value().input_attempts == actions.size());
      CHECK(summary.value().input_skipped >= 199);
      CHECK(!edgellm::replay::qualifies(summary.value().input_executed));
    }
  }
  {
    // Stale padding cannot inflate the eligible operation count: 99,999
    // cancel inputs targeting an already finished request are reported as
    // skipped and never count toward the 100,000 gate.
    std::vector<ScheduledAction> actions;
    actions.reserve(100000);
    actions.push_back(make_action(0, ArrivalAction{1, 2, 1, 0, false}));
    for (Tick tick = 200; tick < 200 + 99999; ++tick) {
      actions.push_back(make_action(tick, CancelAction{0, 0, false, 1}));
    }
    MemorySink sink;
    auto summary = run_episode(profile, actions, sink);
    CHECK(summary.has_value());
    if (summary) {
      CHECK(summary.value().ok);
      CHECK(summary.value().input_attempts == 100000);
      CHECK(summary.value().input_executed <= 4);
      CHECK(summary.value().input_rejected == 0);
      CHECK(summary.value().input_skipped >= 99995);
      CHECK(summary.value().input_executed + summary.value().input_rejected +
                summary.value().input_skipped ==
            summary.value().input_attempts);
      CHECK(!edgellm::replay::qualifies(summary.value().input_executed));
      evidence["padding_attempts"] = summary.value().input_attempts;
      evidence["padding_executed"] = summary.value().input_executed;
      evidence["padding_skipped"] = summary.value().input_skipped;
      evidence["padding_does_not_qualify"] =
          !edgellm::replay::qualifies(summary.value().input_executed);
    }
  }
  {
    // Repeated polls on a live, pending request return no event: 100,000
    // timeouts are reported separately as empty polls and never count toward
    // the eligible operation floor.
    std::vector<ScheduledAction> actions;
    actions.reserve(100001);
    actions.push_back(make_action(0, ArrivalAction{1, 2, 1, 0, false}));
    for (std::uint32_t index = 0; index < 100000; ++index) {
      actions.push_back(make_action(1, ReaderPollAction{0, 0, 1}));
    }
    MemorySink sink;
    auto summary = run_episode(profile, actions, sink);
    CHECK(summary.has_value());
    if (summary) {
      CHECK(summary.value().ok);
      CHECK(summary.value().input_attempts == 100001);
      CHECK(summary.value().input_empty_polls == 100000);
      CHECK(summary.value().input_executed <= 1);
      CHECK(summary.value().input_executed + summary.value().input_rejected +
                summary.value().input_skipped +
                summary.value().input_empty_polls ==
            summary.value().input_attempts);
      CHECK(!edgellm::replay::qualifies(summary.value().input_executed));
      evidence["live_poll_attempts"] = summary.value().input_attempts;
      evidence["live_poll_executed"] = summary.value().input_executed;
      evidence["live_poll_empty"] = summary.value().input_empty_polls;
      evidence["live_poll_does_not_qualify"] =
          !edgellm::replay::qualifies(summary.value().input_executed);
    }
  }
  g_replay["readiness_identity"] = std::move(evidence);
}
void test_checker_negative_controls() {
  {
    std::vector<Transition> rows = valid_emit_trace();
    rows[4].allocation_generation = 2;
    CHECK(expect_violation(rows, Code::wrong_proof_identity, 5));
  }
  {
    std::vector<Transition> rows;
    Transition allocation = base_row(1, TransitionKind::allocate);
    allocation.device = 1;
    allocation.allocation = 1;
    allocation.allocation_generation = 1;
    allocation.capacity_bytes = 64;
    allocation.allocation_class = 1;
    rows.push_back(allocation);
    Transition snapshot = base_row(2, TransitionKind::snapshot);
    snapshot.resident_balance = 0;
    snapshot.pending_balance = 0;
    snapshot.retiring_balance = 0;
    snapshot.slot_balance = 0;
    snapshot.lease_balance = 0;
    snapshot.cap_bytes = 100;
    snapshot.slot_limit_bytes = 4;
    snapshot.class_resident = {0, 0, 0, 0, 0};
    snapshot.physical_live = 64;
    snapshot.physical_peak = 80;
    snapshot.physical_limit = 64;
    rows.push_back(snapshot);
    const std::optional<Violation> first = run_checker(rows, {100, 4});
    CHECK(first && first->code == Code::cap_exceeded && first->seq == 2);
  }
  {
    std::vector<Transition> rows;
    Transition allocation = base_row(1, TransitionKind::allocate);
    allocation.device = 1;
    allocation.allocation = 1;
    allocation.allocation_generation = 1;
    allocation.capacity_bytes = 64;
    allocation.allocation_class = 1;
    rows.push_back(allocation);
    Transition close = base_row(2, TransitionKind::physical_close);
    close.device = 1;
    close.allocation = 1;
    close.allocation_generation = 1;
    close.proof = proof_physical_release;
    rows.push_back(close);
    Transition snapshot = base_row(3, TransitionKind::snapshot);
    snapshot.resident_balance = 0;
    snapshot.pending_balance = 0;
    snapshot.retiring_balance = 0;
    snapshot.slot_balance = 0;
    snapshot.lease_balance = 0;
    snapshot.active_grants = 5;
    snapshot.cap_bytes = 100;
    snapshot.slot_limit_bytes = 4;
    snapshot.class_resident = {0, 0, 0, 0, 0};
    snapshot.physical_live = 0;
    snapshot.physical_peak = 64;
    snapshot.physical_limit = 64;
    rows.push_back(snapshot);
    const std::optional<Violation> first = run_checker(rows, {100, 4});
    CHECK(first && first->code == Code::unsettled_grant && first->seq == 0);
  }
  // Release authority: rollback_no_work cannot resolve an already accepted
  // command, and teardown for an unknown device cannot release another
  // device's lease. Removing the completion and replacing the fence must fail.
  {
    std::vector<Transition> rows = valid_emit_trace();
    Transition rollback = base_row(5, TransitionKind::rollback_no_work);
    rollback.request = 1;
    rollback.slot = 0;
    rollback.generation = 1;
    rollback.epoch = 1;
    rollback.command = 1;
    rollback.proof = proof_proven_no_work;
    rollback.status = StatusCode::ok;
    rows[4] = rollback;
    rows.erase(rows.begin() + 5); // remove the complete row
    for (std::size_t index = 0; index < rows.size(); ++index) {
      rows[index].seq = index + 1;
    }
    CHECK(expect_violation(rows, Code::invalid_transition, 5));
  }
  {
    std::vector<Transition> rows = valid_emit_trace();
    Transition teardown = base_row(5, TransitionKind::teardown_destroyed);
    teardown.proof = proof_context_destroyed;
    teardown.proof_device = 999;
    rows[4] = teardown;
    rows.erase(rows.begin() + 5); // remove the complete row
    for (std::size_t index = 0; index < rows.size(); ++index) {
      rows[index].seq = index + 1;
    }
    CHECK(expect_violation(rows, Code::wrong_proof_identity, 5));
  }
  // Exact request identity on the fence: changing only the request
  // generation must fail.
  {
    std::vector<Transition> rows = valid_emit_trace();
    rows[4].generation = 2;
    CHECK(expect_violation(rows, Code::wrong_proof_identity, 5));
  }
  // Legal pre-acceptance OOM cleanup: a temporary KV allocation for a merely
  // claimed command is not a transferred write and may be physically closed
  // before the proven no-work rollback resolves the claim.
  {
    std::vector<Transition> rows;
    {
      Transition row = base_row(1, TransitionKind::admit);
      row.request = 1;
      row.slot = 0;
      row.generation = 1;
      row.cursor_after = {2, 2, 0, 0};
      rows.push_back(row);
    }
    {
      Transition row = base_row(2, TransitionKind::lease_acquire);
      row.request = 1;
      row.slot = 0;
      row.generation = 1;
      row.epoch = 2;
      row.command = 1;
      rows.push_back(row);
    }
    {
      Transition row = base_row(3, TransitionKind::allocate);
      row.device = 1;
      row.allocation = 2;
      row.allocation_generation = 1;
      row.capacity_bytes = 64;
      row.allocation_class = 3;
      row.request = 1;
      row.slot = 0;
      row.generation = 1;
      row.epoch = 2;
      row.command = 1;
      rows.push_back(row);
    }
    {
      Transition row = base_row(4, TransitionKind::allocate);
      row.device = 1;
      row.allocation = 3;
      row.allocation_generation = 1;
      row.capacity_bytes = 64;
      row.allocation_class = 1;
      row.request = 1;
      row.slot = 0;
      row.generation = 1;
      row.epoch = 2;
      row.command = 1;
      rows.push_back(row);
    }
    {
      Transition row = base_row(5, TransitionKind::physical_close);
      row.request = 1;
      row.slot = 0;
      row.generation = 1;
      row.device = 1;
      row.allocation = 3;
      row.allocation_generation = 1;
      row.proof = proof_physical_release;
      rows.push_back(row);
    }
    {
      Transition row = base_row(6, TransitionKind::physical_close);
      row.request = 1;
      row.slot = 0;
      row.generation = 1;
      row.device = 1;
      row.allocation = 2;
      row.allocation_generation = 1;
      row.proof = proof_physical_release;
      rows.push_back(row);
    }
    {
      Transition row = base_row(7, TransitionKind::rollback_no_work);
      row.request = 1;
      row.slot = 0;
      row.generation = 1;
      row.epoch = 2;
      row.command = 1;
      row.proof = proof_proven_no_work;
      rows.push_back(row);
    }
    {
      Transition row = base_row(8, TransitionKind::publish_terminal);
      row.request = 1;
      row.slot = 0;
      row.generation = 1;
      row.epoch = 2;
      row.reason = TerminalReason::failed;
      row.status = StatusCode::resource_exhausted;
      rows.push_back(row);
    }
    CHECK(!run_checker(rows, {200, 4}));
  }
  // The same allocation after acceptance is a transferred write: closing it
  // before the fence releases the lease is illegal.
  {
    std::vector<Transition> rows;
    {
      Transition row = base_row(1, TransitionKind::admit);
      row.request = 1;
      row.slot = 0;
      row.generation = 1;
      row.cursor_after = {2, 2, 0, 0};
      rows.push_back(row);
    }
    {
      Transition row = base_row(2, TransitionKind::lease_acquire);
      row.request = 1;
      row.slot = 0;
      row.generation = 1;
      row.epoch = 2;
      row.command = 1;
      rows.push_back(row);
    }
    {
      Transition row = base_row(3, TransitionKind::submit_proof);
      row.request = 1;
      row.slot = 0;
      row.generation = 1;
      row.epoch = 2;
      row.command = 1;
      rows.push_back(row);
    }
    {
      Transition row = base_row(4, TransitionKind::allocate);
      row.device = 1;
      row.allocation = 3;
      row.allocation_generation = 1;
      row.capacity_bytes = 64;
      row.allocation_class = 1;
      row.request = 1;
      row.slot = 0;
      row.generation = 1;
      row.epoch = 2;
      row.command = 1;
      rows.push_back(row);
    }
    {
      Transition row = base_row(5, TransitionKind::physical_close);
      row.request = 1;
      row.slot = 0;
      row.generation = 1;
      row.device = 1;
      row.allocation = 3;
      row.allocation_generation = 1;
      row.proof = proof_physical_release;
      rows.push_back(row);
    }
    CHECK(expect_violation(rows, Code::release_while_leased, 5, {200, 4}));
  }
  // Ledger high-water mark: the peak must stay within the cap, cover the
  // current resident + pending total, and never regress within one lifetime.
  {
    Transition snapshot = base_row(1, TransitionKind::snapshot);
    snapshot.resident_balance = 10;
    snapshot.pending_balance = 5;
    snapshot.retiring_balance = 0;
    snapshot.slot_balance = 0;
    snapshot.lease_balance = 0;
    snapshot.cap_bytes = 100;
    snapshot.slot_limit_bytes = 4;
    snapshot.class_resident = {10, 0, 0, 0, 0};
    snapshot.ledger_peak = 101;
    snapshot.physical_live = 0;
    snapshot.physical_peak = 0;
    snapshot.physical_limit = 0;
    const std::optional<Violation> first =
        run_checker(std::vector<Transition>{snapshot}, {100, 4});
    CHECK(first && first->code == Code::cap_exceeded && first->seq == 1);
  }
  {
    Transition snapshot = base_row(1, TransitionKind::snapshot);
    snapshot.resident_balance = 10;
    snapshot.pending_balance = 5;
    snapshot.cap_bytes = 100;
    snapshot.slot_limit_bytes = 4;
    snapshot.class_resident = {10, 0, 0, 0, 0};
    snapshot.ledger_peak = 14;
    const std::optional<Violation> first =
        run_checker(std::vector<Transition>{snapshot}, {100, 4});
    CHECK(first && first->code == Code::invalid_transition && first->seq == 1);
  }
  {
    std::vector<Transition> rows;
    Transition first_snapshot = base_row(1, TransitionKind::snapshot);
    first_snapshot.cap_bytes = 100;
    first_snapshot.slot_limit_bytes = 4;
    first_snapshot.class_resident = {0, 0, 0, 0, 0};
    first_snapshot.ledger_peak = 20;
    rows.push_back(first_snapshot);
    Transition second_snapshot = base_row(2, TransitionKind::snapshot);
    second_snapshot.cap_bytes = 100;
    second_snapshot.slot_limit_bytes = 4;
    second_snapshot.class_resident = {0, 0, 0, 0, 0};
    second_snapshot.ledger_peak = 10;
    rows.push_back(second_snapshot);
    CHECK(expect_violation(rows, Code::invalid_transition, 2, {100, 4}));
  }
  // Real trace mutation: raising only the recorded ledger peak above the cap
  // with otherwise valid balances is rejected at that snapshot row.
  {
    auto loaded = load_profile();
    CHECK(loaded.has_value());
    if (loaded) {
      MemorySink sink;
      auto summary =
          run_episode(loaded.value(),
                      {make_action(0, ArrivalAction{1, 2, 1, 0, false}),
                       make_action(195, ShutdownAction{})},
                      sink);
      CHECK(summary.has_value());
      if (summary) {
        std::vector<Transition> rows = sink.rows();
        std::size_t snapshot_index = rows.size();
        bool found = false;
        for (std::size_t index = rows.size(); index > 0; --index) {
          if (rows[index - 1].kind == TransitionKind::snapshot) {
            snapshot_index = index - 1;
            found = true;
            break;
          }
        }
        CHECK(found);
        if (found) {
          const std::uint64_t snapshot_seq = rows[snapshot_index].seq;
          rows[snapshot_index].ledger_peak = rows[snapshot_index].cap_bytes + 1;
          Checker checker(Checker::Limits{loaded.value().application_bytes,
                                          loaded.value().slot_limit});
          std::optional<Violation> peak_violation;
          for (const Transition &row : rows) {
            if (auto violation = checker.observe(row)) {
              peak_violation = violation;
              break;
            }
          }
          CHECK(peak_violation && peak_violation->code == Code::cap_exceeded &&
                peak_violation->seq == snapshot_seq);
        }
      }
    }
  }
  g_invariants["checker_negative_controls"] =
      edgellm::Json::object({{"wrong_proof_identity", true},
                             {"physical_peak_over_cap", true},
                             {"active_grants_at_final_drain", true},
                             {"rollback_after_accept_rejected", true},
                             {"teardown_wrong_device_rejected", true},
                             {"fence_request_generation_rejected", true},
                             {"oom_temporary_cleanup_accepted", true},
                             {"accepted_write_leased", true},
                             {"ledger_peak_over_cap_rejected", true},
                             {"ledger_peak_below_balances_rejected", true},
                             {"ledger_peak_regression_rejected", true}});
}

void test_fault_identity_and_sink_errors() {
  auto loaded = load_profile();
  CHECK(loaded.has_value());
  if (!loaded) {
    return;
  }
  const Profile &profile = loaded.value();
  // A mandatory fault targeting an unknown logical request 999 must fail the
  // run instead of passing with zero hits.
  {
    std::vector<ScheduledAction> actions;
    actions.push_back(make_action(0, ArrivalAction{1, 2, 1, 0, false}));
    RunOptions options;
    options.faults = {FaultRule{edgellm::mock::CommandKey{999, 1},
                                Phase::submit, Fault::submit_no_work, true}};
    MemorySink sink;
    auto result = run_episode(profile, actions, sink, options);
    CHECK(!result.has_value());
  }
  // Fault rules bind the stable logical request and step ordinal: a rule for
  // arrival 2 does not fire for arrival 1 even after slot reuse, and fires
  // once for arrival 2.
  {
    std::vector<ScheduledAction> actions;
    actions.push_back(make_action(0, ArrivalAction{1, 2, 1, 0, false}));
    actions.push_back(make_action(1000, ArrivalAction{2, 2, 1, 0, false}));
    RunOptions options;
    options.faults = {FaultRule{edgellm::mock::CommandKey{2, 1}, Phase::submit,
                                Fault::submit_no_work, true}};
    MemorySink sink;
    auto result = run_episode(profile, actions, sink, options);
    CHECK(result.has_value());
    if (result) {
      CHECK(result.value().ok);
      CHECK(result.value().fault_hits == 1);
      std::vector<TerminalReason> reasons;
      for (const Transition &row : sink.rows()) {
        if (row.kind == TransitionKind::publish_terminal) {
          reasons.push_back(row.reason);
        }
      }
      CHECK(reasons.size() == 2);
      if (reasons.size() == 2) {
        CHECK(reasons[0] == TerminalReason::max_tokens);
        CHECK(reasons[1] == TerminalReason::failed);
      }
    }
  }
  edgellm::Json fault_identity = edgellm::Json::object();
  fault_identity["mandatory_unknown_fault_rejected"] = true;
  fault_identity["stable_binding_hits"] = 1;
  fault_identity["stable_binding_target_nonmatching"] = true;
  g_replay["fault_identity"] = std::move(fault_identity);
  // A trace sink that rejects one physical-close row fails the run instead of
  // reporting success; an advertised dropped count also fails the run.
  {
    class FailingSink final : public edgellm::replay::TraceSink {
    public:
      explicit FailingSink(bool fail_on_physical_close, std::uint64_t dropped)
          : fail_on_physical_close_(fail_on_physical_close), dropped_(dropped) {
      }
      edgellm::Result<void> append(const Transition &row) override {
        if (fail_on_physical_close_ &&
            row.kind == TransitionKind::physical_close) {
          return edgellm::fail<void>(edgellm::Error(
              StatusCode::io_error, "sink: rejected physical close row"));
        }
        return delegate_.append(row);
      }
      [[nodiscard]] std::string digest() const override {
        return delegate_.digest();
      }
      [[nodiscard]] std::uint64_t dropped() const noexcept override {
        return dropped_;
      }

    private:
      bool fail_on_physical_close_ = false;
      std::uint64_t dropped_ = 0;
      edgellm::replay::MemorySink delegate_;
    };
    const std::vector<ScheduledAction> actions = deadline_scenario();
    FailingSink failing(true, 0);
    auto failed = edgellm::replay::run(
        profile,
        std::span<const ScheduledAction>(actions.data(), actions.size()),
        failing);
    CHECK(!failed.has_value());
    FailingSink dropping(false, 3);
    auto dropped = edgellm::replay::run(
        profile,
        std::span<const ScheduledAction>(actions.data(), actions.size()),
        dropping);
    CHECK(dropped.has_value());
    if (dropped) {
      CHECK(dropped.value().dropped >= 3);
      CHECK(!dropped.value().ok);
      edgellm::Json sink_evidence = edgellm::Json::object();
      sink_evidence["failing_sink_rejected"] = true;
      sink_evidence["dropped_sink_reported"] = dropped.value().dropped;
      sink_evidence["dropped_sink_failed_run"] = !dropped.value().ok;
      g_replay["sink_errors"] = std::move(sink_evidence);
    }
  }
}

void test_scenario_matrix() {
  auto loaded = load_profile();
  CHECK(loaded.has_value());
  if (!loaded) {
    return;
  }
  const Profile &profile = loaded.value();

  // Mailbox overflow with a one-token mailbox and no reader poll: the prior
  // emitted token is preserved and the stream terminates slow_reader.
  {
    std::vector<ScheduledAction> actions;
    actions.push_back(make_action(0, ArrivalAction{1, 2, 3, 0, false}));
    MemorySink sink;
    auto summary = run_episode(profile, actions, sink);
    CHECK(summary.has_value());
    if (summary) {
      CHECK(summary.value().ok);
      std::uint64_t emits = 0;
      bool slow_reader = false;
      for (const Transition &row : sink.rows()) {
        if (row.kind == TransitionKind::emit) {
          ++emits;
        }
        if (row.kind == TransitionKind::publish_terminal &&
            row.reason == TerminalReason::slow_reader) {
          slow_reader = true;
        }
      }
      CHECK(emits == 1);
      CHECK(slow_reader);
    }
  }

  // Repeated cancellation publishes exactly one terminal; the second timer is
  // stale and ignored while the fence resolves the retained lease.
  {
    std::vector<ScheduledAction> actions;
    actions.push_back(make_action(0, ArrivalAction{1, 2, 4, 0, false}));
    actions.push_back(make_action(10, CancelAction{1, 1, false}));
    actions.push_back(make_action(20, CancelAction{1, 1, false}));
    MemorySink sink;
    auto summary = run_episode(profile, actions, sink);
    CHECK(summary.has_value());
    if (summary) {
      CHECK(summary.value().ok);
      std::uint64_t terminals = 0;
      std::uint64_t emits = 0;
      for (const Transition &row : sink.rows()) {
        if (row.request == 1 && row.kind == TransitionKind::publish_terminal) {
          CHECK(row.reason == TerminalReason::cancelled);
          ++terminals;
        }
        if (row.request == 1 && row.kind == TransitionKind::emit) {
          ++emits;
        }
      }
      CHECK(terminals == 1);
      CHECK(emits == 0);
    }
  }

  // Detaching the reader still requires exactly one logical terminal.
  {
    std::vector<ScheduledAction> actions;
    actions.push_back(make_action(0, ArrivalAction{1, 2, 4, 0, false}));
    actions.push_back(make_action(10, CancelAction{1, 1, true}));
    MemorySink sink;
    auto summary = run_episode(profile, actions, sink);
    CHECK(summary.has_value());
    if (summary) {
      CHECK(summary.value().ok);
      std::uint64_t terminals = 0;
      bool detached = false;
      for (const Transition &row : sink.rows()) {
        if (row.kind == TransitionKind::detach) {
          detached = true;
        }
        if (row.request == 1 && row.kind == TransitionKind::publish_terminal) {
          ++terminals;
        }
      }
      CHECK(detached);
      CHECK(terminals == 1);
    }
  }

  // Configured EOS token terminates the request after the sampled token.
  {
    std::vector<ScheduledAction> actions;
    actions.push_back(make_action(0, ArrivalAction{1, 1, 4, 0, false}));
    RunOptions options;
    // Arrival id 1 synthesizes prompt token 13; greedy next token is 14.
    options.eos = 14;
    MemorySink sink;
    auto summary = run_episode(profile, actions, sink, options);
    CHECK(summary.has_value());
    if (summary) {
      CHECK(summary.value().ok);
      bool eos = false;
      for (const Transition &row : sink.rows()) {
        if (row.kind == TransitionKind::publish_terminal &&
            row.reason == TerminalReason::eos) {
          eos = true;
        }
      }
      CHECK(eos);
    }
  }

  // Scripted backend faults through the real dispatch table: failed prepare,
  // explicit no-work submit and delayed readiness each resolve to one terminal
  // through the deterministic replay path.
  {
    const edgellm::mock::CommandKey wildcard{0, 0};
    std::vector<ScheduledAction> actions;
    actions.push_back(make_action(0, ArrivalAction{1, 2, 2, 0, false}));
    RunOptions options;
    options.faults = {
        FaultRule{wildcard, Phase::prepare, Fault::failed_prepare, true}};
    MemorySink sink;
    auto summary = run_episode(profile, actions, sink, options);
    CHECK(summary.has_value());
    if (summary) {
      CHECK(summary.value().ok);
      std::uint64_t terminals = 0;
      for (const Transition &row : sink.rows()) {
        if (row.request == 1 && row.kind == TransitionKind::publish_terminal) {
          CHECK(row.reason == TerminalReason::failed);
          ++terminals;
        }
      }
      CHECK(terminals == 1);
    }
  }
  {
    const edgellm::mock::CommandKey wildcard{0, 0};
    std::vector<ScheduledAction> actions;
    actions.push_back(make_action(0, ArrivalAction{1, 2, 2, 0, false}));
    RunOptions options;
    options.faults = {
        FaultRule{wildcard, Phase::submit, Fault::submit_no_work, true}};
    MemorySink sink;
    auto summary = run_episode(profile, actions, sink, options);
    CHECK(summary.has_value());
    if (summary) {
      CHECK(summary.value().ok);
      std::uint64_t terminals = 0;
      for (const Transition &row : sink.rows()) {
        if (row.request == 1 && row.kind == TransitionKind::publish_terminal) {
          ++terminals;
        }
      }
      CHECK(terminals == 1);
    }
  }
  {
    const edgellm::mock::CommandKey wildcard{0, 0};
    std::vector<ScheduledAction> actions;
    actions.push_back(make_action(0, ArrivalAction{1, 2, 1, 0, false}));
    RunOptions options;
    options.faults = {
        FaultRule{wildcard, Phase::submit, Fault::delayed_ready, true}};
    MemorySink sink;
    auto summary = run_episode(profile, actions, sink, options);
    CHECK(summary.has_value());
    if (summary) {
      CHECK(summary.value().ok);
      std::uint64_t terminals = 0;
      for (const Transition &row : sink.rows()) {
        if (row.request == 1 && row.kind == TransitionKind::publish_terminal) {
          CHECK(row.reason == TerminalReason::max_tokens);
          ++terminals;
        }
      }
      CHECK(terminals == 1);
    }
  }
}

// ---------------------------------------------------------------------------
// Task 5: seeded qualification and deterministic failure minimization.
// ---------------------------------------------------------------------------

void test_golden_and_generation() {
  CHECK(edgellm::replay::golden_vector_matches());
  g_minimize["golden_vector_ok"] = edgellm::replay::golden_vector_matches();
  auto loaded = load_profile();
  CHECK(loaded.has_value());
  if (!loaded) {
    return;
  }
  const Profile &profile = loaded.value();
  auto first = edgellm::replay::generate(profile, 1801, 256);
  auto second = edgellm::replay::generate(profile, 1801, 256);
  CHECK(first.has_value() && second.has_value());
  if (!first || !second) {
    return;
  }
  auto first_bytes = edgellm::replay::encode_scenario(first.value());
  auto second_bytes = edgellm::replay::encode_scenario(second.value());
  CHECK(first_bytes.has_value() && second_bytes.has_value());
  if (first_bytes && second_bytes) {
    CHECK(first_bytes.value() == second_bytes.value());
    auto decoded =
        edgellm::replay::decode_scenario(first_bytes.value(), profile);
    CHECK(decoded.has_value());
    if (decoded) {
      auto reencoded = edgellm::replay::encode_scenario(decoded.value());
      CHECK(reencoded.has_value());
      if (reencoded) {
        CHECK(reencoded.value() == first_bytes.value());
      }
    }
  }
  // Generated scenarios preserve the requested input action count.
  auto generated = edgellm::replay::generate(profile, 1801, 2000);
  CHECK(generated.has_value());
  if (generated) {
    std::size_t total = 0;
    bool bounded = true;
    for (const edgellm::replay::Episode &episode : generated.value().episodes) {
      total += episode.actions.size();
      bounded = bounded && episode.actions.size() > 0 &&
                episode.actions.size() <= 8192;
    }
    CHECK(total >= 2000);
    CHECK(bounded);
    CHECK(!generated.value().episodes.empty());
  }
}

void test_minimal_repro() {
  auto loaded = load_profile();
  CHECK(loaded.has_value());
  if (!loaded) {
    return;
  }
  const Profile &profile = loaded.value();
  edgellm::replay::Scenario scenario;
  scenario.profile = profile;
  scenario.seed = 1801;
  scenario.requested_actions = 0;
  scenario.generator_version = edgellm::replay::kGeneratorVersion;
  edgellm::replay::Episode episode;
  const auto add = [&](Tick tick, Action action) {
    ScheduledAction scheduled;
    scheduled.tick = tick;
    scheduled.event_class = edgellm::mock::class_of(action);
    scheduled.action = std::move(action);
    episode.actions.push_back(std::move(scheduled));
  };
  // The Task 1 mutation (early reclaim of arrival 1's leased root) is
  // surrounded by an irrelevant request, a later distinct fault on arrival 3
  // and a trailing shutdown.
  add(0, ArrivalAction{1, 2, 1, 0, false});
  add(145, DeviceReadyAction{1, 1, 1});
  add(300, ArrivalAction{2, 2, 1, 0, false});
  add(500, DeviceReadyAction{1, 1, 1});
  add(700, ArrivalAction{3, 1, 1, 0, false});
  add(845, DeviceReadyAction{1, 1, 1});
  add(1000, ShutdownAction{});
  scenario.episodes.push_back(std::move(episode));
  scenario.injections.push_back(edgellm::replay::Injection{
      1, edgellm::replay::InjectionKind::illegal_reclaim});
  scenario.injections.push_back(edgellm::replay::Injection{
      3, edgellm::replay::InjectionKind::duplicate_terminal});
  edgellm::replay::FailureSignature signature;
  signature.code = Code::reclaim_while_leased;
  signature.phase = "reclaim";
  signature.target_arrival = 1;
  auto reduced = edgellm::replay::minimize(scenario, signature);
  CHECK(reduced.has_value());
  if (!reduced) {
    return;
  }
  const edgellm::replay::Reproducer &repro = reduced.value();
  CHECK(repro.reproduces);
  CHECK(repro.predecessor_passes);
  CHECK(repro.no_removable_action);
  CHECK(repro.reduction_complete);
  CHECK(repro.minimized.episodes.size() == 1);
  if (!repro.minimized.episodes.empty()) {
    CHECK(repro.minimized.episodes.front().actions.size() < 7);
  }
  CHECK(edgellm::replay::reproduces_failure(repro.minimized, signature));
  // Exact logical target validation: a signature naming a different logical
  // arrival is invalid input and must not reproduce or reduce.
  {
    edgellm::replay::FailureSignature wrong_target = signature;
    wrong_target.target_arrival = 999;
    edgellm::replay::ReproductionStatus wrong_status =
        edgellm::replay::ReproductionStatus::clean;
    CHECK(!edgellm::replay::reproduces_failure(repro.minimized, wrong_target,
                                               nullptr, &wrong_status));
    CHECK(wrong_status == edgellm::replay::ReproductionStatus::invalid_input);
    auto bad = edgellm::replay::minimize(scenario, wrong_target);
    CHECK(!bad.has_value());
    edgellm::replay::Scenario dangling = scenario;
    dangling.injections.clear();
    dangling.injections.push_back(edgellm::replay::Injection{
        999, edgellm::replay::InjectionKind::illegal_reclaim});
    CHECK(!edgellm::replay::reproduces_failure(dangling, signature));
    g_minimize["wrong_target_rejected"] = true;
    g_minimize["dangling_injection_rejected"] = true;
  }
  g_minimize["reproduces"] = repro.reproduces;
  g_minimize["predecessor_passes"] = repro.predecessor_passes;
  g_minimize["no_removable_action"] = repro.no_removable_action;
  g_minimize["reduction_complete"] = repro.reduction_complete;
  g_minimize["original_actions"] =
      repro.original.episodes.empty()
          ? 0
          : repro.original.episodes.front().actions.size();
  g_minimize["minimized_actions"] =
      repro.minimized.episodes.empty()
          ? 0
          : repro.minimized.episodes.front().actions.size();
  g_minimize["original_digest"] = repro.original_digest;
  g_minimize["minimized_digest"] = repro.minimized_digest;
}

void test_failure_preservation() {
  auto loaded = load_profile();
  CHECK(loaded.has_value());
  if (!loaded) {
    return;
  }
  const Profile &profile = loaded.value();
  const std::string temp_dir = m205_results_root() + "/failure-preservation";
  std::error_code ignored;
  std::filesystem::remove_all(temp_dir, ignored);
  edgellm::replay::CampaignOptions options;
  options.second_pass_transform =
      edgellm::replay::SecondPassTransform::shutdown_shift_1ns;
  const std::array<std::uint64_t, 1> seeds = {1801};
  auto result =
      edgellm::replay::run_campaign(profile, seeds, 60, temp_dir, options);
  CHECK(result.has_value());
  if (!result) {
    return;
  }
  const edgellm::replay::CampaignResult &campaign = result.value();
  CHECK(!campaign.ok);
  CHECK(campaign.failure_preserved);
  CHECK(!campaign.failure.differing_field.empty());
  CHECK(!campaign.failure_fixture.empty());
  CHECK(std::filesystem::exists(campaign.failure_fixture));
  CHECK(std::filesystem::exists(temp_dir + "/pass1-ep0.jsonl"));
  CHECK(std::filesystem::exists(temp_dir + "/pass2-ep0.jsonl"));
  CHECK(std::filesystem::exists(temp_dir + "/pass1-ep0.input.json"));
  CHECK(campaign.failure_scenario.episodes.size() == 1);
  // The preserved fixture carries the comparison recipe and round-trips; the
  // observed divergence minimizes from the decoded fixture inputs, and the
  // actual serialized files reproduce through the CLI.
  std::ifstream fixture_file(campaign.failure_fixture, std::ios::binary);
  std::ostringstream fixture_text;
  fixture_text << fixture_file.rdbuf();
  auto fixture = edgellm::replay::decode_fixture(fixture_text.str(), profile);
  CHECK(fixture.has_value());
  bool transform_preserved = false;
  if (fixture) {
    CHECK(fixture.value().second.differing_field ==
          campaign.failure.differing_field);
    CHECK(fixture.value().second.phase == campaign.failure.phase);
    transform_preserved =
        fixture.value().first.second_pass_transform ==
        edgellm::replay::SecondPassTransform::shutdown_shift_1ns;
    CHECK(transform_preserved);
  }
  CHECK(fixture.has_value());
  const std::string minimized_path = temp_dir + "/minimal.json";
  const int cli_failure_replay =
      run_trace_replay_cli("replay --profile " + profile_argument() +
                           " --input \"" + campaign.failure_fixture + "\"");
  const int cli_minimize = run_trace_replay_cli(
      "minimize --profile " + profile_argument() + " --input \"" +
      campaign.failure_fixture + "\" --out \"" + minimized_path + "\"");
  const int cli_minimized_replay =
      run_trace_replay_cli("replay --profile " + profile_argument() +
                           " --input \"" + minimized_path + "\"");
  CHECK(cli_failure_replay == 1);
  CHECK(cli_minimize == 0);
  CHECK(cli_minimized_replay == 1);
  CHECK(std::filesystem::exists(minimized_path));
  if (!fixture) {
    return;
  }
  auto reduced =
      edgellm::replay::minimize(fixture.value().first, fixture.value().second);
  CHECK(reduced.has_value());
  if (reduced) {
    CHECK(reduced.value().reproduces);
    CHECK(reduced.value().predecessor_passes);
    CHECK(reduced.value().no_removable_action);
    CHECK(reduced.value().reduction_complete);
    CHECK(reduced.value().minimized.episodes.size() == 1);
    if (!reduced.value().minimized.episodes.empty()) {
      CHECK(reduced.value().minimized.episodes.front().actions.size() <
            fixture.value().first.episodes.front().actions.size());
    }
    CHECK(edgellm::replay::reproduces_failure(reduced.value().minimized,
                                              fixture.value().second));
    std::ifstream minimized_file(minimized_path, std::ios::binary);
    std::ostringstream minimized_text;
    minimized_text << minimized_file.rdbuf();
    auto decoded_minimized =
        edgellm::replay::decode_fixture(minimized_text.str(), profile);
    CHECK(decoded_minimized.has_value());
    bool minimized_round_trips = false;
    if (decoded_minimized) {
      minimized_round_trips =
          decoded_minimized.value().first.second_pass_transform ==
              edgellm::replay::SecondPassTransform::shutdown_shift_1ns &&
          edgellm::replay::reproduces_failure(decoded_minimized.value().first,
                                              decoded_minimized.value().second);
    }
    CHECK(minimized_round_trips);
    edgellm::Json preserved = edgellm::Json::object();
    preserved["failure_preserved"] = campaign.failure_preserved;
    preserved["failure_fixture_exists"] =
        std::filesystem::exists(campaign.failure_fixture);
    preserved["pass1_trace_preserved"] =
        std::filesystem::exists(temp_dir + "/pass1-ep0.jsonl");
    preserved["pass2_trace_preserved"] =
        std::filesystem::exists(temp_dir + "/pass2-ep0.jsonl");
    preserved["episode_input_preserved"] =
        std::filesystem::exists(temp_dir + "/pass1-ep0.input.json");
    preserved["differing_field"] = campaign.failure.differing_field;
    preserved["minimized_reproduces"] = reduced.value().reproduces;
    preserved["minimized_complete"] = reduced.value().reduction_complete;
    preserved["fixture_round_trips"] = fixture.has_value();
    preserved["transform_recipe_preserved"] = transform_preserved;
    preserved["minimized_fixture_round_trips"] = minimized_round_trips;
    preserved["cli_failure_replay_exit"] = cli_failure_replay;
    preserved["cli_minimize_exit"] = cli_minimize;
    preserved["cli_minimized_replay_exit"] = cli_minimized_replay;
    CHECK(preserved["failure_preserved"].get<bool>());
    CHECK(preserved["failure_fixture_exists"].get<bool>());
    CHECK(preserved["pass1_trace_preserved"].get<bool>());
    CHECK(preserved["pass2_trace_preserved"].get<bool>());
    CHECK(preserved["episode_input_preserved"].get<bool>());
    CHECK(!preserved["differing_field"].get<std::string>().empty());
    CHECK(preserved["minimized_reproduces"].get<bool>());
    CHECK(preserved["minimized_complete"].get<bool>());
    CHECK(preserved["fixture_round_trips"].get<bool>());
    CHECK(preserved["transform_recipe_preserved"].get<bool>());
    CHECK(preserved["minimized_fixture_round_trips"].get<bool>());
    g_minimize["failure_preservation"] = std::move(preserved);
  }
  std::filesystem::remove_all(temp_dir, ignored);
}

void test_later_failure_preservation() {
  auto loaded = load_profile();
  CHECK(loaded.has_value());
  if (!loaded) {
    return;
  }
  const Profile &profile = loaded.value();
  const std::string temp_dir =
      m205_results_root() + "/later-failure-preservation";
  std::error_code ignored;
  std::filesystem::remove_all(temp_dir, ignored);
  edgellm::replay::CampaignOptions options;
  options.second_pass_transform =
      edgellm::replay::SecondPassTransform::first_arrival_shift_1ns;
  options.second_pass_from_episode = 15;
  const std::array<std::uint64_t, 1> seeds = {1801};
  // Eligible executed actions through episode 14 are 3251, so target 3252
  // reaches episode index 15 before the floor is met.
  auto result =
      edgellm::replay::run_campaign(profile, seeds, 3252, temp_dir, options);
  CHECK(result.has_value());
  if (!result) {
    std::filesystem::remove_all(temp_dir, ignored);
    return;
  }
  const edgellm::replay::CampaignResult &campaign = result.value();
  CHECK(!campaign.ok);
  CHECK(campaign.failure_preserved);
  CHECK(!campaign.failure.differing_field.empty());
  CHECK(!campaign.failure_fixture.empty());
  CHECK(std::filesystem::exists(campaign.failure_fixture));
  CHECK(campaign.failure_scenario.episodes.size() == 1);
  CHECK(std::filesystem::exists(temp_dir + "/pass1-ep15.jsonl"));
  CHECK(std::filesystem::exists(temp_dir + "/pass2-ep15.jsonl"));
  CHECK(std::filesystem::exists(temp_dir + "/pass1-ep15.input.json"));
  CHECK(!std::filesystem::exists(temp_dir + "/pass1-ep0.jsonl"));
  std::size_t fixture_actions = 0;
  if (!campaign.failure_scenario.episodes.empty()) {
    fixture_actions = campaign.failure_scenario.episodes.front().actions.size();
  }
  CHECK(fixture_actions > 0 && fixture_actions < 100);
  std::ifstream fixture_file(campaign.failure_fixture, std::ios::binary);
  std::ostringstream fixture_text;
  fixture_text << fixture_file.rdbuf();
  auto fixture = edgellm::replay::decode_fixture(fixture_text.str(), profile);
  CHECK(fixture.has_value());
  bool recipe_preserved = false;
  bool trimmed_episode = false;
  if (fixture) {
    CHECK(fixture.value().second.differing_field ==
          campaign.failure.differing_field);
    recipe_preserved =
        fixture.value().first.second_pass_transform ==
        edgellm::replay::SecondPassTransform::first_arrival_shift_1ns;
    trimmed_episode = fixture.value().first.episodes.size() == 1 &&
                      fixture.value().first.episodes.front().actions.size() ==
                          fixture_actions;
  }
  CHECK(recipe_preserved);
  CHECK(trimmed_episode);
  const std::string minimized_path = temp_dir + "/minimal.json";
  const int cli_failure_replay =
      run_trace_replay_cli("replay --profile " + profile_argument() +
                           " --input \"" + campaign.failure_fixture + "\"");
  const int cli_minimize = run_trace_replay_cli(
      "minimize --profile " + profile_argument() + " --input \"" +
      campaign.failure_fixture + "\" --out \"" + minimized_path + "\"");
  const int cli_minimized_replay =
      run_trace_replay_cli("replay --profile " + profile_argument() +
                           " --input \"" + minimized_path + "\"");
  CHECK(cli_failure_replay == 1);
  CHECK(cli_minimize == 0);
  CHECK(cli_minimized_replay == 1);
  edgellm::Json preserved = edgellm::Json::object();
  preserved["failure_preserved"] = campaign.failure_preserved;
  preserved["failure_fixture_exists"] =
      std::filesystem::exists(campaign.failure_fixture);
  preserved["failing_episode"] = 15;
  preserved["fixture_episodes"] =
      fixture ? fixture.value().first.episodes.size() : 0;
  preserved["fixture_actions"] = fixture_actions;
  preserved["prefix_trimmed"] = fixture_actions > 0 && fixture_actions < 100;
  preserved["recipe_preserved"] = recipe_preserved;
  preserved["fixture_round_trips"] = fixture.has_value();
  preserved["passing_episode_files_pruned"] =
      !std::filesystem::exists(temp_dir + "/pass1-ep0.jsonl");
  preserved["cli_failure_replay_exit"] = cli_failure_replay;
  preserved["cli_minimize_exit"] = cli_minimize;
  preserved["cli_minimized_replay_exit"] = cli_minimized_replay;
  g_minimize["later_failure_preservation"] = std::move(preserved);
  std::filesystem::remove_all(temp_dir, ignored);
}

void test_drain_failure_and_invalid_fixtures() {
  auto loaded = load_profile();
  CHECK(loaded.has_value());
  if (!loaded) {
    return;
  }
  const Profile &profile = loaded.value();
  const std::string temp_dir = m205_results_root() + "/drain-and-invalid";
  std::error_code ignored;
  std::filesystem::remove_all(temp_dir, ignored);
  std::filesystem::create_directories(temp_dir, ignored);
  const auto write_file = [](const std::string &path, const std::string &text) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    output.write(text.data(), static_cast<std::streamsize>(text.size()));
    return static_cast<bool>(output);
  };

  // A failure first detected at full drain is preserved with the explicit
  // drain phase, counts the failed episode's violation, and replays and
  // minimizes through the CLI with exits 1/0/1 while retaining shutdown.
  {
    edgellm::replay::CampaignOptions options;
    options.synthetic_drain_leak = true;
    const std::array<std::uint64_t, 1> seeds = {1801};
    auto result = edgellm::replay::run_campaign(
        profile, seeds, 60, temp_dir + "/campaign", options);
    CHECK(result.has_value());
    if (result) {
      const edgellm::replay::CampaignResult &campaign = result.value();
      CHECK(!campaign.ok);
      CHECK(campaign.failure_preserved);
      CHECK(campaign.failure.code == Code::unsettled_grant);
      CHECK(campaign.failure.phase == "drain");
      CHECK(!campaign.failure_fixture.empty());
      CHECK(std::filesystem::exists(campaign.failure_fixture));
      CHECK(!campaign.seeds.empty());
      if (!campaign.seeds.empty()) {
        CHECK(campaign.seeds.front().violations > 0);
      }
      CHECK(campaign.failure_scenario.episodes.size() == 1);
      bool fixture_has_shutdown = false;
      if (!campaign.failure_scenario.episodes.empty()) {
        for (const edgellm::replay::ScheduledAction &action :
             campaign.failure_scenario.episodes.front().actions) {
          if (std::holds_alternative<edgellm::mock::ShutdownAction>(
                  action.action)) {
            fixture_has_shutdown = true;
          }
        }
      }
      CHECK(fixture_has_shutdown);
      const std::string minimized_path = temp_dir + "/minimal.json";
      const int cli_replay =
          run_trace_replay_cli("replay --profile " + profile_argument() +
                               " --input \"" + campaign.failure_fixture + "\"");
      const int cli_minimize = run_trace_replay_cli(
          "minimize --profile " + profile_argument() + " --input \"" +
          campaign.failure_fixture + "\" --out \"" + minimized_path + "\"");
      const int cli_minimized_replay =
          run_trace_replay_cli("replay --profile " + profile_argument() +
                               " --input \"" + minimized_path + "\"");
      CHECK(cli_replay == 1);
      CHECK(cli_minimize == 0);
      CHECK(cli_minimized_replay == 1);
      std::string minimized_text;
      {
        std::ifstream input(minimized_path, std::ios::binary);
        std::ostringstream buffer;
        buffer << input.rdbuf();
        minimized_text = buffer.str();
      }
      auto decoded = edgellm::replay::decode_fixture(minimized_text, profile);
      CHECK(decoded.has_value());
      bool minimized_retains_shutdown = false;
      bool minimized_keeps_drain_leak = false;
      std::size_t minimized_actions = 0;
      if (decoded) {
        minimized_keeps_drain_leak = decoded.value().first.synthetic_drain_leak;
        if (!decoded.value().first.episodes.empty()) {
          minimized_actions =
              decoded.value().first.episodes.front().actions.size();
          for (const edgellm::replay::ScheduledAction &action :
               decoded.value().first.episodes.front().actions) {
            if (std::holds_alternative<edgellm::mock::ShutdownAction>(
                    action.action)) {
              minimized_retains_shutdown = true;
            }
          }
        }
        CHECK(edgellm::replay::reproduces_failure(decoded.value().first,
                                                  decoded.value().second));
      }
      CHECK(minimized_retains_shutdown);
      CHECK(minimized_keeps_drain_leak);
      CHECK(minimized_actions >= 1 && minimized_actions <= 2);
      edgellm::Json drain = edgellm::Json::object();
      drain["failure_preserved"] = campaign.failure_preserved;
      drain["failure_code"] =
          std::string(edgellm::replay::code_text(campaign.failure.code));
      drain["failure_phase"] = campaign.failure.phase;
      drain["failed_episode_violations_counted"] =
          !campaign.seeds.empty() && campaign.seeds.front().violations > 0;
      drain["failure_fixture_has_shutdown"] = fixture_has_shutdown;
      drain["minimized_retains_shutdown"] = minimized_retains_shutdown;
      drain["minimized_keeps_drain_leak"] = minimized_keeps_drain_leak;
      drain["minimized_actions"] = minimized_actions;
      drain["cli_failure_replay_exit"] = cli_replay;
      drain["cli_minimize_exit"] = cli_minimize;
      drain["cli_minimized_replay_exit"] = cli_minimized_replay;
      g_minimize["drain_failure"] = std::move(drain);
    }
  }

  // Invalid fixtures and a changed profile are invalid input (exit 2), not a
  // clean run: wrong target arrival and profile digest mismatch.
  {
    edgellm::replay::Scenario scenario;
    scenario.profile = profile;
    scenario.seed = 1801;
    scenario.requested_actions = 3;
    scenario.generator_version = edgellm::replay::kGeneratorVersion;
    edgellm::replay::Episode episode;
    const auto add = [&](Tick tick, Action action) {
      ScheduledAction scheduled;
      scheduled.tick = tick;
      scheduled.event_class = edgellm::mock::class_of(action);
      scheduled.action = std::move(action);
      episode.actions.push_back(std::move(scheduled));
    };
    add(0, ArrivalAction{1, 2, 1, 0, false});
    add(145, DeviceReadyAction{1, 1, 1});
    add(195, ShutdownAction{});
    scenario.episodes.push_back(std::move(episode));
    scenario.injections.push_back(edgellm::replay::Injection{
        1, edgellm::replay::InjectionKind::illegal_reclaim});
    edgellm::replay::FailureSignature signature;
    signature.code = Code::reclaim_while_leased;
    signature.phase = "reclaim";
    signature.target_arrival = 1;
    auto fixture = edgellm::replay::encode_fixture(scenario, signature);
    CHECK(fixture.has_value());
    bool wrong_target_replay_ok = false;
    bool wrong_target_minimize_ok = false;
    bool profile_mismatch_replay_ok = false;
    bool profile_mismatch_minimize_ok = false;
    bool digest_changes_with_cost = false;
    if (fixture) {
      const std::string valid_path = temp_dir + "/valid-fixture.json";
      const std::string wrong_path = temp_dir + "/wrong-target.json";
      const std::string minimized_path = temp_dir + "/valid-minimal.json";
      CHECK(write_file(valid_path, fixture.value() + "\n"));
      const int valid_replay =
          run_trace_replay_cli("replay --profile " + profile_argument() +
                               " --input \"" + valid_path + "\"");
      const int valid_minimize = run_trace_replay_cli(
          "minimize --profile " + profile_argument() + " --input \"" +
          valid_path + "\" --out \"" + minimized_path + "\"");
      const int valid_minimized_replay =
          run_trace_replay_cli("replay --profile " + profile_argument() +
                               " --input \"" + minimized_path + "\"");
      CHECK(valid_replay == 1);
      CHECK(valid_minimize == 0);
      CHECK(valid_minimized_replay == 1);

      std::string wrong_text = fixture.value();
      const std::string needle = "\"target_arrival\":1";
      const auto found = wrong_text.find(needle);
      CHECK(found != std::string::npos);
      if (found != std::string::npos) {
        wrong_text.replace(found, needle.size(), "\"target_arrival\":999");
      }
      CHECK(write_file(wrong_path, wrong_text + "\n"));
      const int wrong_replay =
          run_trace_replay_cli("replay --profile " + profile_argument() +
                               " --input \"" + wrong_path + "\"");
      const int wrong_minimize = run_trace_replay_cli(
          "minimize --profile " + profile_argument() + " --input \"" +
          wrong_path + "\" --out \"" + temp_dir + "/wrong-min.json\"");
      wrong_target_replay_ok = wrong_replay == 2;
      wrong_target_minimize_ok = wrong_minimize == 2;
      CHECK(wrong_target_replay_ok);
      CHECK(wrong_target_minimize_ok);

      const std::string profile_text =
          edgellm::test::read_file("configs/test_profiles/lifecycle.json");
      std::string changed_text = profile_text;
      const std::string cost_needle = "\"base_ns\": 100";
      const auto cost_found = changed_text.find(cost_needle);
      CHECK(cost_found != std::string::npos);
      if (cost_found != std::string::npos) {
        changed_text.replace(cost_found, cost_needle.size(),
                             "\"base_ns\": 101");
      }
      auto changed = parse_profile_text(changed_text);
      CHECK(changed.has_value());
      if (changed) {
        digest_changes_with_cost = changed.value().digest != profile.digest;
      }
      CHECK(digest_changes_with_cost);
      const std::string changed_profile_path =
          temp_dir + "/profile-base-ns-101.json";
      CHECK(write_file(changed_profile_path, changed_text));
      const int mismatch_replay =
          run_trace_replay_cli("replay --profile \"" + changed_profile_path +
                               "\" --input \"" + valid_path + "\"");
      const int mismatch_minimize = run_trace_replay_cli(
          "minimize --profile \"" + changed_profile_path + "\" --input \"" +
          valid_path + "\" --out \"" + temp_dir + "/mismatch-min.json\"");
      profile_mismatch_replay_ok = mismatch_replay == 2;
      profile_mismatch_minimize_ok = mismatch_minimize == 2;
      CHECK(profile_mismatch_replay_ok);
      CHECK(profile_mismatch_minimize_ok);
    }
    edgellm::Json invalid = edgellm::Json::object();
    invalid["wrong_target_replay_exit_2"] = wrong_target_replay_ok;
    invalid["wrong_target_minimize_exit_2"] = wrong_target_minimize_ok;
    invalid["profile_digest_changes_with_cost"] = digest_changes_with_cost;
    invalid["profile_mismatch_replay_exit_2"] = profile_mismatch_replay_ok;
    invalid["profile_mismatch_minimize_exit_2"] = profile_mismatch_minimize_ok;
    g_minimize["invalid_fixtures"] = std::move(invalid);
  }
  std::filesystem::remove_all(temp_dir, ignored);
}

void test_short_campaign() {
  CHECK(edgellm::replay::qualifies(100000));
  CHECK(!edgellm::replay::qualifies(99999));
  edgellm::replay::Coverage missing_preempt;
  missing_preempt.submit = 1;
  missing_preempt.reserve = 1;
  missing_preempt.complete = 1;
  missing_preempt.fail = 1;
  missing_preempt.reclaim = 1;
  missing_preempt.cancel = 1;
  missing_preempt.stop = 1;
  missing_preempt.delayed_faults = 1;
  missing_preempt.reordered = 1;
  missing_preempt.stale = 1;
  const bool missing_preempt_passes =
      edgellm::replay::coverage_complete(missing_preempt);
  CHECK(!edgellm::replay::qualifies(99999) && !missing_preempt_passes);
  g_qualification["short_campaign_ok"] =
      !edgellm::replay::qualifies(99999) && !missing_preempt_passes;
}

void test_qualification() {
  auto loaded = load_profile();
  CHECK(loaded.has_value());
  if (!loaded) {
    return;
  }
  const Profile &profile = loaded.value();
  CHECK(profile.campaign_seeds.size() == 4);
  const std::string root = m205_results_root();
  const std::string temp_dir = root + "/qualification-campaign";
  std::error_code ignored;
  std::filesystem::remove_all(temp_dir, ignored);
  auto result = edgellm::replay::run_campaign(
      profile,
      std::span<const std::uint64_t>(profile.campaign_seeds.data(),
                                     profile.campaign_seeds.size()),
      static_cast<std::size_t>(profile.actions_per_seed), temp_dir);
  CHECK(result.has_value());
  if (!result) {
    std::fprintf(stderr, "qualification error: %s\n",
                 std::string(result.error().context()).c_str());
    return;
  }
  const edgellm::replay::CampaignResult &campaign = result.value();
  if (!campaign.ok) {
    std::fprintf(
        stderr,
        "qualification detail: %s distinct=%llu failure=%s phase=%s "
        "target=%llu field=%s fixture=%s\n",
        campaign.failure_detail.c_str(),
        static_cast<unsigned long long>(campaign.distinct_actions),
        edgellm::replay::code_text(campaign.failure.code).c_str(),
        campaign.failure.phase.c_str(),
        static_cast<unsigned long long>(campaign.failure.target_arrival),
        campaign.failure.differing_field.c_str(),
        campaign.failure_fixture.c_str());
    for (const edgellm::replay::SeedResult &seed : campaign.seeds) {
      std::fprintf(stderr,
                   "seed %llu exec=%llu pass2=%llu in_eq=%d tr_eq=%d ok=%d "
                   "drop=%llu viol=%llu\n",
                   static_cast<unsigned long long>(seed.seed),
                   static_cast<unsigned long long>(seed.executed_actions),
                   static_cast<unsigned long long>(seed.second_pass_actions),
                   seed.inputs_equal ? 1 : 0, seed.traces_equal ? 1 : 0,
                   seed.ok ? 1 : 0,
                   static_cast<unsigned long long>(seed.dropped),
                   static_cast<unsigned long long>(seed.violations));
    }
  }
  CHECK(campaign.ok);
  CHECK(campaign.qualifies);
  CHECK(campaign.distinct_actions >= 100000);
  CHECK(edgellm::replay::coverage_complete(campaign.coverage));
  CHECK(campaign.seeds.size() == 4);
  for (const edgellm::replay::SeedResult &seed : campaign.seeds) {
    CHECK(seed.ok);
    CHECK(seed.inputs_equal);
    CHECK(seed.traces_equal);
    CHECK(seed.executed_actions >= profile.actions_per_seed);
    CHECK(seed.attempts == seed.executed_actions + seed.rejected +
                               seed.skipped + seed.empty_polls);
    CHECK(seed.rejected > 0);
    CHECK(seed.skipped > 0);
    CHECK(seed.violations == 0);
    CHECK(seed.dropped == 0);
  }
  const auto coverage_buckets = [](const edgellm::replay::Coverage &coverage) {
    edgellm::Json buckets = edgellm::Json::object();
    buckets["submit"] = coverage.submit;
    buckets["reserve"] = coverage.reserve;
    buckets["preempt"] = coverage.preempt;
    buckets["complete"] = coverage.complete;
    buckets["fail"] = coverage.fail;
    buckets["reclaim"] = coverage.reclaim;
    buckets["cancel"] = coverage.cancel;
    buckets["stop"] = coverage.stop;
    buckets["delayed_faults"] = coverage.delayed_faults;
    buckets["reordered"] = coverage.reordered;
    buckets["stale"] = coverage.stale;
    return buckets;
  };
  edgellm::Json qualification_entry = edgellm::Json::object();
  qualification_entry["generator_version"] = edgellm::replay::kGeneratorVersion;
  qualification_entry["distinct_actions"] = campaign.distinct_actions;
  qualification_entry["passes"] = 2;
  qualification_entry["qualifies"] = campaign.qualifies;
  qualification_entry["ok"] = campaign.ok;
  edgellm::Json seeds = edgellm::Json::array();
  for (const edgellm::replay::SeedResult &seed : campaign.seeds) {
    edgellm::Json entry = edgellm::Json::object();
    entry["seed"] = seed.seed;
    entry["executed_actions"] = seed.executed_actions;
    entry["second_pass_actions"] = seed.second_pass_actions;
    entry["attempts"] = seed.attempts;
    entry["rejected"] = seed.rejected;
    entry["skipped"] = seed.skipped;
    entry["empty_polls"] = seed.empty_polls;
    entry["generated_events"] = seed.generated_events;
    entry["episodes"] = seed.episodes;
    entry["input_digest"] = seed.input_digest;
    entry["input_digest_second"] = seed.input_digest_second;
    entry["trace_digest"] = seed.trace_digest;
    entry["trace_digest_second"] = seed.trace_digest_second;
    entry["inputs_equal"] = seed.inputs_equal;
    entry["traces_equal"] = seed.traces_equal;
    entry["violations"] = seed.violations;
    entry["dropped"] = seed.dropped;
    entry["ok"] = seed.ok;
    entry["coverage"] = coverage_buckets(seed.coverage);
    seeds.push_back(std::move(entry));
  }
  qualification_entry["seeds"] = std::move(seeds);
  qualification_entry["coverage"] = coverage_buckets(campaign.coverage);
  for (auto &[key, value] : qualification_entry.items()) {
    g_qualification[key] = value;
  }
  bool combined_ok = campaign.ok;
  const char *nightly_env = std::getenv("EDGELLM_M205_NIGHTLY_SEED");
  if (nightly_env != nullptr && *nightly_env != '\0') {
    const std::uint64_t nightly_seed =
        static_cast<std::uint64_t>(std::strtoull(nightly_env, nullptr, 10));
    if (nightly_seed != 0) {
      const std::array<std::uint64_t, 1> nightly{nightly_seed};
      const std::string nightly_dir =
          root + "/qualification-nightly-" + std::to_string(nightly_seed);
      std::filesystem::remove_all(nightly_dir, ignored);
      auto extra = edgellm::replay::run_campaign(
          profile, nightly, static_cast<std::size_t>(profile.nightly_actions),
          nightly_dir);
      CHECK(extra.has_value());
      if (extra) {
        CHECK(extra.value().ok);
        combined_ok = combined_ok && extra.value().ok;
        if (!extra.value().ok) {
          // Keep the failing nightly directory (including failure.json,
          // failing traces and episode inputs) under EDGELLM_M205_RESULTS for
          // CI upload and offline reduction.
          g_qualification["nightly_failure_directory"] = nightly_dir;
          g_qualification["nightly_failure_preserved"] =
              extra.value().failure_preserved;
          g_qualification["nightly_failure_fixture"] =
              extra.value().failure_fixture;
        }
        CHECK(extra.value().qualifies);
        CHECK(extra.value().distinct_actions >= profile.nightly_actions);
        CHECK(edgellm::replay::coverage_complete(extra.value().coverage));
        g_qualification["nightly_seed"] = nightly_seed;
        for (const edgellm::replay::SeedResult &seed : extra.value().seeds) {
          edgellm::Json entry = edgellm::Json::object();
          entry["seed"] = seed.seed;
          entry["executed_actions"] = seed.executed_actions;
          entry["second_pass_actions"] = seed.second_pass_actions;
          entry["attempts"] = seed.attempts;
          entry["rejected"] = seed.rejected;
          entry["skipped"] = seed.skipped;
          entry["empty_polls"] = seed.empty_polls;
          entry["generated_events"] = seed.generated_events;
          entry["episodes"] = seed.episodes;
          entry["input_digest"] = seed.input_digest;
          entry["input_digest_second"] = seed.input_digest_second;
          entry["trace_digest"] = seed.trace_digest;
          entry["trace_digest_second"] = seed.trace_digest_second;
          entry["inputs_equal"] = seed.inputs_equal;
          entry["traces_equal"] = seed.traces_equal;
          entry["violations"] = seed.violations;
          entry["dropped"] = seed.dropped;
          entry["ok"] = seed.ok;
          entry["coverage"] = coverage_buckets(seed.coverage);
          g_qualification["seeds"].push_back(std::move(entry));
        }
        if (extra.value().ok) {
          std::filesystem::remove_all(nightly_dir, ignored);
        }
      }
    }
  }
  {
    // Aggregate every field over the same seed set recorded in `seeds` (the
    // fixed seeds plus any nightly seed) so the CLI summary and CTest summary
    // stay consistent with the per-seed rows.
    std::uint64_t executed_actions = 0;
    std::uint64_t attempts = 0;
    std::uint64_t rejected = 0;
    std::uint64_t skipped = 0;
    std::uint64_t empty_polls = 0;
    std::uint64_t generated = 0;
    const std::array<std::string_view, 11> bucket_names = {
        "submit", "reserve", "preempt",        "complete",  "fail", "reclaim",
        "cancel", "stop",    "delayed_faults", "reordered", "stale"};
    std::array<std::uint64_t, bucket_names.size()> buckets{};
    for (const auto &entry : g_qualification["seeds"]) {
      if (!entry.is_object()) {
        continue;
      }
      const std::uint64_t entry_attempts =
          entry["attempts"].get<std::uint64_t>();
      const std::uint64_t entry_executed =
          entry["executed_actions"].get<std::uint64_t>();
      const std::uint64_t entry_rejected =
          entry["rejected"].get<std::uint64_t>();
      const std::uint64_t entry_skipped = entry["skipped"].get<std::uint64_t>();
      const std::uint64_t entry_empty =
          entry["empty_polls"].get<std::uint64_t>();
      executed_actions += entry_executed;
      attempts += entry_attempts;
      rejected += entry_rejected;
      skipped += entry_skipped;
      empty_polls += entry_empty;
      generated += entry["generated_events"].get<std::uint64_t>();
      CHECK(entry_attempts ==
            entry_executed + entry_rejected + entry_skipped + entry_empty);
      CHECK(entry_rejected > 0);
      CHECK(entry_skipped > 0);
      const edgellm::Json &entry_coverage = entry["coverage"];
      CHECK(entry_coverage.is_object());
      for (std::size_t index = 0; index < bucket_names.size(); ++index) {
        buckets[index] += entry_coverage[std::string(bucket_names[index])]
                              .get<std::uint64_t>();
      }
    }
    g_qualification["distinct_actions"] = executed_actions;
    g_qualification["qualifies"] = edgellm::replay::qualifies(executed_actions);
    g_qualification["ok"] = combined_ok;
    g_qualification["attempts"] = attempts;
    g_qualification["rejected"] = rejected;
    g_qualification["skipped"] = skipped;
    g_qualification["empty_polls"] = empty_polls;
    g_qualification["generated_events"] = generated;
    edgellm::Json coverage = edgellm::Json::object();
    for (std::size_t index = 0; index < bucket_names.size(); ++index) {
      coverage[std::string(bucket_names[index])] = buckets[index];
    }
    g_qualification["coverage"] = std::move(coverage);
  }
  if (campaign.ok) {
    std::filesystem::remove_all(temp_dir, ignored);
  }
}

} // namespace

int main(int argc, char **argv) {
  const std::string_view mode =
      argc > 1 ? std::string_view(argv[1]) : std::string_view("invariants");
  if (mode == "invariants") {
    test_illegal_reclaim();
    test_mutations();
    test_checker_negative_controls();
  } else if (mode == "clock") {
    test_tied_events();
    test_clock_rejections_and_timers();
    test_profile_cost_and_tokens();
    test_invalid_script();
  } else if (mode == "replay") {
    test_deadline_at_fence();
    test_trace_canonical_encoding();
    test_pressure_frontier();
    test_fresh_replay();
    test_trace_privacy();
    test_serialization_preserves_checker();
    test_readiness_identity_and_virtual_cost();
    test_fault_identity_and_sink_errors();
    test_scenario_matrix();
  } else if (mode == "minimize") {
    test_golden_and_generation();
    test_minimal_repro();
    test_failure_preservation();
    test_later_failure_preservation();
    test_drain_failure_and_invalid_fixtures();
  } else if (mode == "qualification") {
    test_short_campaign();
    test_qualification();
  } else {
    std::fprintf(stderr, "unknown mode: %.*s\n", static_cast<int>(mode.size()),
                 mode.data());
    return 2;
  }
  const bool ok = edgellm::test::failures == 0;
  const auto write = [&](const char *name, const char *case_name,
                         edgellm::Json payload) {
    payload["schema"] = 1;
    payload["case"] = case_name;
    payload["ok"] = ok;
    payload["check_failures"] = edgellm::test::failures;
    edgellm::test::m205::write_result(name, payload);
  };
  if (mode == "invariants") {
    write("invariants", "T-M2-05.invariants", g_invariants);
  } else if (mode == "clock") {
    write("clock", "T-M2-05.clock", g_clock);
  } else if (mode == "replay") {
    write("replay", "T-M2-05.replay", g_replay);
  } else if (mode == "minimize") {
    write("minimize", "T-M2-05.minimize", g_minimize);
  } else if (mode == "qualification") {
    write("qualification", "T-M2-05.qualification", g_qualification);
  }
  if (edgellm::test::failures != 0) {
    std::fprintf(stderr, "%d check(s) failed\n", edgellm::test::failures);
    return 1;
  }
  return 0;
}
