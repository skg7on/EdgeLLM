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

#include <cstdint>
#include <cstdio>
#include <limits>
#include <string_view>
#include <type_traits>
#include <variant>
#include <vector>

#include <edgellm/engine.hpp>

#include "runtime/queue.hpp"
#include "runtime/request_table.hpp"
#include "test_support.hpp"

namespace {

using edgellm::Action;
using edgellm::ActionKind;
using edgellm::Deadline;
using edgellm::Event;
using edgellm::Mailbox;
using edgellm::Phase;
using edgellm::RequestHandle;
using edgellm::RequestKey;
using edgellm::RequestSpec;
using edgellm::RequestTable;
using edgellm::SamplingOptions;
using edgellm::StatusCode;
using edgellm::TerminalEvent;
using edgellm::TokenEvent;
using edgellm::TokenId;

// The handle is move-only and transfers its obligation without throwing.
static_assert(!std::is_copy_constructible_v<RequestHandle>);
static_assert(!std::is_copy_assignable_v<RequestHandle>);
static_assert(std::is_nothrow_move_constructible_v<RequestHandle>);
static_assert(std::is_nothrow_move_assignable_v<RequestHandle>);

void test_full_ring_keeps_first_terminal() {
  auto box = Mailbox::from(1);
  CHECK(box.has_value());
  if (!box)
    return;
  Mailbox &mailbox = box.value();

  CHECK(mailbox.try_push(TokenEvent{7, 41, 5}));
  CHECK(mailbox.finish(TerminalEvent::cancelled(7)));
  // The terminal is fixed: a duplicate finish and any push are rejected.
  CHECK(!mailbox.finish(TerminalEvent::deadline(7)));
  CHECK(!mailbox.try_push(TokenEvent{7, 42, 6}));

  auto first = mailbox.try_pop();
  CHECK(first.has_value());
  if (first) {
    const TokenEvent *token = std::get_if<TokenEvent>(&first.value());
    CHECK(token != nullptr);
    if (token != nullptr) {
      CHECK(token->id == 7);
      CHECK(token->token == 41);
      CHECK(token->position == 5);
    }
  }

  auto second = mailbox.try_pop();
  CHECK(second.has_value());
  if (second) {
    const TerminalEvent *terminal = std::get_if<TerminalEvent>(&second.value());
    CHECK(terminal != nullptr);
    if (terminal != nullptr) {
      CHECK(terminal->id() == 7);
      CHECK(terminal->status() == StatusCode::cancelled);
    }
  }

  auto third = mailbox.try_pop();
  CHECK(!third.has_value());
  if (!third)
    CHECK(third.error().code() == StatusCode::invalid_argument);
}

void test_ring_wrap_and_independent_terminal_capacity() {
  auto box = Mailbox::from(2);
  CHECK(box.has_value());
  if (!box)
    return;
  Mailbox &mailbox = box.value();

  CHECK(mailbox.try_push(TokenEvent{1, 10, 0}));
  CHECK(mailbox.try_push(TokenEvent{1, 11, 1}));
  auto first = mailbox.try_pop();
  auto second = mailbox.try_pop();
  CHECK(first.has_value() &&
        std::get<TokenEvent>(first.value()).token == 10);
  CHECK(second.has_value() &&
        std::get<TokenEvent>(second.value()).token == 11);

  // Wrap: reuse the vacated cells without disturbing the terminal cell.
  CHECK(mailbox.try_push(TokenEvent{1, 12, 2}));
  CHECK(mailbox.try_push(TokenEvent{1, 13, 3}));
  CHECK(!mailbox.try_push(TokenEvent{1, 14, 4}));
  auto third = mailbox.try_pop();
  auto fourth = mailbox.try_pop();
  CHECK(third.has_value() && std::get<TokenEvent>(third.value()).token == 12);
  CHECK(fourth.has_value() && std::get<TokenEvent>(fourth.value()).token == 13);

  // The terminal cell is independent of the two token cells.
  CHECK(mailbox.finish(TerminalEvent::eos(1)));
  auto terminal = mailbox.try_pop();
  CHECK(terminal.has_value());
  if (terminal)
    CHECK(std::holds_alternative<TerminalEvent>(terminal.value()));
}

void test_live_empty_mailbox_reports_timeout() {
  auto box = Mailbox::from(1);
  CHECK(box.has_value());
  if (!box)
    return;
  auto empty = box.value().try_pop();
  CHECK(!empty.has_value());
  if (!empty)
    CHECK(empty.error().code() == StatusCode::timeout);
}

void test_zero_capacity_rejected() {
  CHECK(!Mailbox::from(0).has_value());
}

void test_request_spec_rejects_malformed_input() {
  const Deadline deadline = Deadline::max();
  const SamplingOptions greedy = SamplingOptions::greedy();

  CHECK(!RequestSpec::from({}, 0, greedy, 0, deadline).has_value());

  CHECK(!RequestSpec::from({1, -1, 2}, 0, greedy, 0, deadline).has_value());

  // Prompt plus generated history must fit a uint32_t cursor count.
  CHECK(!RequestSpec::from({1, 2}, std::numeric_limits<std::uint32_t>::max(),
                           greedy, 0, deadline)
             .has_value());

  auto spec = RequestSpec::from({1, 2, 3}, 4, greedy, 7, deadline, 9);
  CHECK(spec.has_value());
  if (spec) {
    CHECK(spec.value().prompt().size() == 3);
    CHECK(spec.value().max_new_tokens() == 4);
    CHECK(spec.value().isolation_domain() == 7);
    CHECK(spec.value().seed() == 9);
  }
}

// Independent transition matrix, encoded from the plan's grouped rows rather
// than from the production reducer, so a transcription error in either is a
// test failure.
std::optional<Phase> expected_next(Phase from, ActionKind action) {
  using P = Phase;
  using A = ActionKind;
  const bool control = action == A::Cancel || action == A::Detach ||
                       action == A::Shutdown || action == A::Deadline;
  const bool fenced = action == A::Progress || action == A::LastStep ||
                      action == A::Error || action == A::Overflow ||
                      action == A::Fence;

  if ((control || fenced) &&
      (from == P::Finished || from == P::Failed || from == P::Cancelled)) {
    return from;
  }
  if (fenced && from == P::Draining && action != A::Fence) {
    return from;
  }

  switch (action) {
  case A::Admit:
    return from == P::Queued ? std::optional{P::Runnable} : std::nullopt;
  case A::ZeroOutput:
    return from == P::Queued ? std::optional{P::Finished} : std::nullopt;
  case A::Dispatch:
    return from == P::Runnable ? std::optional{P::InFlight} : std::nullopt;
  case A::Preempt:
    return from == P::Runnable ? std::optional{P::Preempted} : std::nullopt;
  case A::Replay:
    return from == P::Preempted ? std::optional{P::Queued} : std::nullopt;
  case A::Progress:
    return from == P::InFlight ? std::optional{P::Runnable} : std::nullopt;
  case A::LastStep:
    return from == P::InFlight ? std::optional{P::Finished} : std::nullopt;
  case A::Error:
    return from == P::InFlight ? std::optional{P::Failed} : std::nullopt;
  case A::Overflow:
    return from == P::InFlight ? std::optional{P::Cancelled} : std::nullopt;
  case A::Fence:
    return from == P::Draining ? std::optional{P::Cancelled} : std::nullopt;
  case A::Cancel:
  case A::Detach:
  case A::Shutdown:
  case A::Deadline:
    switch (from) {
    case P::Queued:
    case P::Runnable:
    case P::Preempted:
      return std::optional{P::Cancelled};
    case P::InFlight:
      return std::optional{P::Draining};
    case P::Draining:
      return std::optional{P::Draining};
    default:
      return std::nullopt;
    }
  }
  return std::nullopt;
}

struct DrivenRequest {
  RequestTable table;
  RequestKey key{};
  std::uint64_t epoch = 1;
};

DrivenRequest drive_to(Phase phase) {
  // A one-slot table and a first allocation always succeed.
  RequestTable table = std::move(RequestTable::from(1).value());
  RequestKey k = table.allocate(100).value();
  std::uint64_t epoch = 1;

  switch (phase) {
  case Phase::Queued:
    break;
  case Phase::Runnable:
    (void)table.apply(k, Action{ActionKind::Admit, 0});
    break;
  case Phase::InFlight:
    (void)table.apply(k, Action{ActionKind::Admit, 0});
    if (auto d = table.apply(k, Action{ActionKind::Dispatch, 0}))
      epoch = d.value().epoch;
    break;
  case Phase::Draining:
    (void)table.apply(k, Action{ActionKind::Admit, 0});
    if (auto d = table.apply(k, Action{ActionKind::Dispatch, 0}))
      epoch = d.value().epoch;
    (void)table.apply(k, Action{ActionKind::Cancel, 0});
    break;
  case Phase::Preempted:
    (void)table.apply(k, Action{ActionKind::Admit, 0});
    (void)table.apply(k, Action{ActionKind::Preempt, 0});
    break;
  case Phase::Finished:
    (void)table.apply(k, Action{ActionKind::Admit, 0});
    if (auto d = table.apply(k, Action{ActionKind::Dispatch, 0})) {
      epoch = d.value().epoch;
      (void)table.apply(k, Action{ActionKind::LastStep, epoch});
    }
    break;
  case Phase::Failed:
    (void)table.apply(k, Action{ActionKind::Admit, 0});
    if (auto d = table.apply(k, Action{ActionKind::Dispatch, 0})) {
      epoch = d.value().epoch;
      (void)table.apply(k, Action{ActionKind::Error, epoch});
    }
    break;
  case Phase::Cancelled:
    (void)table.apply(k, Action{ActionKind::Cancel, 0});
    break;
  case Phase::Free:
    // Recycle the slot: cancel, detach the reader, then recycle.
    (void)table.apply(k, Action{ActionKind::Cancel, 0});
    table.release_client(k);
    (void)table.try_recycle(k);
    break;
  }
  return {std::move(table), k, epoch};
}

bool is_fenced_action(ActionKind action) {
  switch (action) {
  case ActionKind::Progress:
  case ActionKind::LastStep:
  case ActionKind::Error:
  case ActionKind::Overflow:
  case ActionKind::Fence:
    return true;
  default:
    return false;
  }
}

void test_all_state_action_pairs() {
  constexpr Phase kPhases[] = {Phase::Queued,      Phase::Runnable,
                               Phase::InFlight,    Phase::Draining,
                               Phase::Preempted,   Phase::Finished,
                               Phase::Cancelled,   Phase::Failed};
  constexpr ActionKind kActions[] = {
      ActionKind::Admit,      ActionKind::ZeroOutput, ActionKind::Dispatch,
      ActionKind::Preempt,    ActionKind::Replay,     ActionKind::Progress,
      ActionKind::LastStep,   ActionKind::Error,      ActionKind::Overflow,
      ActionKind::Fence,      ActionKind::Cancel,     ActionKind::Detach,
      ActionKind::Shutdown,   ActionKind::Deadline};

  for (Phase phase : kPhases) {
    for (ActionKind action : kActions) {
      DrivenRequest driven = drive_to(phase);
      const std::uint64_t epoch =
          is_fenced_action(action) ? driven.epoch : 0;
      auto result = driven.table.apply(driven.key, Action{action, epoch});
      auto expected = expected_next(phase, action);

      if (expected.has_value()) {
        CHECK(result.has_value());
        if (result) {
          auto observed = driven.table.phase_of(driven.key);
          CHECK(observed.has_value());
          if (observed)
            CHECK(observed.value() == *expected);
        }
      } else {
        CHECK(!result.has_value());
        if (!result)
          CHECK(result.error().code() == StatusCode::internal_invariant);
        // No mutation on rejection.
        auto observed = driven.table.phase_of(driven.key);
        CHECK(observed.has_value());
        if (observed)
          CHECK(observed.value() == phase);
      }
    }
  }
}

void test_stale_keys_rejected_before_indexing() {
  auto table = RequestTable::from(2);
  CHECK(table.has_value());
  if (!table)
    return;
  // Out-of-range slot.
  auto out_of_range =
      table.value().apply(RequestKey{99, 1}, Action{ActionKind::Admit, 0});
  CHECK(!out_of_range.has_value());
  if (!out_of_range)
    CHECK(out_of_range.error().code() == StatusCode::invalid_argument);

  // Stale generation on a reused slot.
  auto first = table.value().allocate(1);
  CHECK(first.has_value());
  if (!first)
    return;
  RequestKey old_key = first.value();
  CHECK(table.value().apply(old_key, Action{ActionKind::Cancel, 0}).has_value());
  table.value().release_client(old_key);
  CHECK(table.value().try_recycle(old_key).has_value());
  auto second = table.value().allocate(2);
  CHECK(second.has_value());
  if (!second)
    return;
  CHECK(second.value().slot == old_key.slot);
  CHECK(second.value().generation == old_key.generation + 1);
  // The old generation can no longer address the successor.
  auto stale = table.value().apply(old_key, Action{ActionKind::Cancel, 0});
  CHECK(!stale.has_value());
  if (!stale)
    CHECK(stale.error().code() == StatusCode::invalid_argument);
}

void test_reuse_requires_both_releases() {
  // Order 1: client release, then fence.
  {
    RequestTable t = std::move(RequestTable::from(1).value());
    RequestKey old = t.allocate(10).value();
    CHECK(t.apply(old, Action{ActionKind::Admit, 0}).has_value());
    const std::uint64_t epoch =
        t.apply(old, Action{ActionKind::Dispatch, 0}).value().epoch;
    CHECK(t.apply(old, Action{ActionKind::Cancel, 0}).has_value());

    t.release_client(old);
    auto after_client = t.try_recycle(old);
    CHECK(after_client.has_value() && !after_client.value());
    CHECK(t.apply(old, Action{ActionKind::Fence, epoch}).has_value());
    auto after_fence = t.try_recycle(old);
    CHECK(after_fence.has_value() && after_fence.value());

    auto next = t.allocate(11).value();
    CHECK(next.slot == old.slot && next.generation == old.generation + 1);
    auto stale = t.apply(old, Action{ActionKind::Cancel, 0});
    CHECK(!stale.has_value());
    if (!stale)
      CHECK(stale.error().code() == StatusCode::invalid_argument);
    CHECK(t.terminal_count(next).value() == 0);
  }

  // Order 2: fence, then client release.
  {
    RequestTable t = std::move(RequestTable::from(1).value());
    RequestKey old = t.allocate(12).value();
    CHECK(t.apply(old, Action{ActionKind::Admit, 0}).has_value());
    const std::uint64_t epoch =
        t.apply(old, Action{ActionKind::Dispatch, 0}).value().epoch;
    CHECK(t.apply(old, Action{ActionKind::Cancel, 0}).has_value());

    CHECK(t.apply(old, Action{ActionKind::Fence, epoch}).has_value());
    auto after_fence = t.try_recycle(old);
    CHECK(after_fence.has_value() && !after_fence.value());
    t.release_client(old);
    auto after_client = t.try_recycle(old);
    CHECK(after_client.has_value() && after_client.value());
  }
}

void test_generation_wrap_and_epoch_exhaustion() {
  auto table = RequestTable::from(2);
  CHECK(table.has_value());
  if (!table)
    return;
  RequestTable t = std::move(table.value());

  // Slot 0 is about to wrap its generation.
  t.set_generation_for_test(0, std::numeric_limits<std::uint32_t>::max() - 1);
  auto first = t.allocate(20);
  CHECK(first.has_value());
  if (!first)
    return;
  CHECK(first.value().slot == 0);
  CHECK(first.value().generation == std::numeric_limits<std::uint32_t>::max());

  // Recycle slot 0; the next allocation must retire it and use slot 1.
  CHECK(t.apply(first.value(), Action{ActionKind::Cancel, 0}).has_value());
  t.release_client(first.value());
  CHECK(t.try_recycle(first.value()).has_value());

  auto second = t.allocate(21);
  CHECK(second.has_value());
  if (!second)
    return;
  CHECK(second.value().slot == 1);
  CHECK(second.value().generation == 1);

  // Epoch exhaustion on the healthy second slot fails before wrap and issues
  // no new work.
  RequestKey k = second.value();
  CHECK(t.apply(k, Action{ActionKind::Admit, 0}).has_value());
  t.set_epoch_for_test(k, std::numeric_limits<std::uint64_t>::max());
  auto exhausted = t.apply(k, Action{ActionKind::Dispatch, 0});
  CHECK(!exhausted.has_value());
  if (!exhausted)
    CHECK(exhausted.error().code() == StatusCode::resource_exhausted);
  // Still Runnable: no lease was issued and no phase advanced.
  auto phase = t.phase_of(k);
  CHECK(phase.has_value() && phase.value() == Phase::Runnable);
}

} // namespace

int main() {
  test_full_ring_keeps_first_terminal();
  test_ring_wrap_and_independent_terminal_capacity();
  test_live_empty_mailbox_reports_timeout();
  test_zero_capacity_rejected();
  test_request_spec_rejects_malformed_input();
  test_all_state_action_pairs();
  test_stale_keys_rejected_before_indexing();
  test_reuse_requires_both_releases();
  test_generation_wrap_and_epoch_exhaustion();

  if (edgellm::test::failures == 0) {
    std::printf("request_lifecycle: pass\n");
    return 0;
  }
  std::fprintf(stderr, "request_lifecycle: %d failures\n",
               edgellm::test::failures);
  return 1;
}
