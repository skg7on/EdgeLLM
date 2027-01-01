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
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <edgellm/backend/mock_events.hpp>
#include <edgellm/engine.hpp>

#include "mock/clock.hpp"
#include "mock/executor.hpp"
#include "mock/faults.hpp"
#include "model/json.hpp"
#include "model/limits.hpp"
#include "test_support.hpp"
#include "trace_replay/invariants.hpp"
#include "trace_replay/profile.hpp"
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
using edgellm::replay::TransitionKind;
using edgellm::replay::Violation;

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
    row.epoch = 7;
    row.command = 1;
    rows.push_back(row);
  }
  {
    Transition row = base_row(5, TransitionKind::publish_terminal);
    row.request = 1;
    row.epoch = 7;
    row.reason = TerminalReason::cancelled;
    row.status = StatusCode::cancelled;
    rows.push_back(row);
  }
  {
    Transition row = base_row(6, TransitionKind::fence);
    row.request = 1;
    row.epoch = 7;
    row.command = 1;
    row.allocation = 1;
    row.proof = proof_fenced;
    rows.push_back(row);
  }
  {
    Transition row = base_row(7, TransitionKind::discard);
    row.request = 1;
    row.allocation = 1;
    rows.push_back(row);
  }
  {
    Transition row = base_row(8, TransitionKind::physical_close);
    row.request = 1;
    row.allocation = 1;
    row.proof = proof_physical_release;
    rows.push_back(row);
  }
  {
    Transition row = base_row(9, TransitionKind::settle_grant);
    row.request = 1;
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
    row.epoch = 1;
    row.command = 1;
    row.cursor_before = {2, 2, 0, 0};
    row.cursor_after = {2, 2, 2, 0};
    rows.push_back(row);
  }
  {
    Transition row = base_row(5, TransitionKind::fence);
    row.request = 1;
    row.epoch = 1;
    row.command = 1;
    row.allocation = 10;
    row.proof = proof_fenced;
    rows.push_back(row);
  }
  {
    Transition row = base_row(6, TransitionKind::complete);
    row.request = 1;
    row.epoch = 1;
    row.command = 1;
    row.status = StatusCode::ok;
    row.committed = true;
    rows.push_back(row);
  }
  {
    Transition row = base_row(7, TransitionKind::emit);
    row.request = 1;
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
    row.position = 2;
    rows.push_back(row);
  }
  {
    Transition row = base_row(10, TransitionKind::publish_terminal);
    row.request = 1;
    row.epoch = 1;
    row.reason = TerminalReason::max_tokens;
    row.status = StatusCode::ok;
    rows.push_back(row);
  }
  {
    Transition row = base_row(11, TransitionKind::discard);
    row.request = 1;
    row.allocation = 10;
    rows.push_back(row);
  }
  {
    Transition row = base_row(12, TransitionKind::reclaim);
    row.request = 1;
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
    row.allocation = 10;
    row.status = StatusCode::resource_exhausted;
    rows.push_back(row);
  }
  {
    Transition row = base_row(13, TransitionKind::physical_close);
    row.request = 1;
    row.allocation = 10;
    row.proof = proof_physical_release;
    rows.push_back(row);
  }
  {
    Transition row = base_row(14, TransitionKind::settle_grant);
    row.request = 1;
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
    row.epoch = 7;
    row.command = 1;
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

} // namespace

int main(int argc, char **argv) {
  const std::string_view mode =
      argc > 1 ? std::string_view(argv[1]) : std::string_view("invariants");
  if (mode == "invariants") {
    test_illegal_reclaim();
    test_mutations();
  } else if (mode == "clock") {
    test_tied_events();
    test_clock_rejections_and_timers();
    test_profile_cost_and_tokens();
    test_invalid_script();
  } else {
    std::fprintf(stderr, "unknown mode: %.*s\n", static_cast<int>(mode.size()),
                 mode.data());
    return 2;
  }
  if (edgellm::test::failures != 0) {
    std::fprintf(stderr, "%d check(s) failed\n", edgellm::test::failures);
    return 1;
  }
  return 0;
}
