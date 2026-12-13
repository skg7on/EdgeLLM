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

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <string_view>
#include <type_traits>
#include <variant>
#include <vector>

#include <edgellm/engine.hpp>
#include <nlohmann/json.hpp>

#include "runtime/engine_internal.hpp"
#include "runtime/queue.hpp"
#include "runtime/request_table.hpp"
#include "test_support.hpp"

namespace {

using edgellm::Action;
using edgellm::ActionKind;
using edgellm::Deadline;
using edgellm::EngineLimits;
using edgellm::Event;
using edgellm::IdSource;
using edgellm::Ingress;
using edgellm::Mailbox;
using edgellm::Phase;
using edgellm::RawLimits;
using edgellm::RequestHandle;
using edgellm::RequestKey;
using edgellm::RequestSpec;
using edgellm::RequestTable;
using edgellm::Result;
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
  CHECK(first.has_value() && std::get<TokenEvent>(first.value()).token == 10);
  CHECK(second.has_value() && std::get<TokenEvent>(second.value()).token == 11);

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

void test_zero_capacity_rejected() { CHECK(!Mailbox::from(0).has_value()); }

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
  const bool fenced = action == A::Retry || action == A::ControlCommit ||
                      action == A::Progress || action == A::LastStep ||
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
  case A::Retry:
    return from == P::InFlight ? std::optional{P::Preempted} : std::nullopt;
  case A::ControlCommit:
    return from == P::InFlight ? std::optional{P::Cancelled} : std::nullopt;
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
  case A::Quarantine:
    switch (from) {
    case P::Queued:
    case P::Runnable:
    case P::Preempted:
      return std::optional{P::Failed};
    case P::InFlight:
      return std::optional{P::Draining};
    case P::Draining:
    case P::Finished:
    case P::Failed:
    case P::Cancelled:
      return std::optional{from};
    default:
      return std::nullopt;
    }
  case A::TeardownVerified:
    if (from == P::Draining) {
      return std::optional{P::Failed};
    }
    if (from == P::Finished || from == P::Failed || from == P::Cancelled) {
      return std::optional{from};
    }
    return std::nullopt;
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
  case ActionKind::Retry:
  case ActionKind::ControlCommit:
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

// A fenced Retry is the only transition that recovers an invalidated source:
// InFlight -> Preempted, releasing exactly one device lease with no
// publication. A stale epoch is rejected without mutation and a second retry
// from the wrong phase is an invalid transition; the rebuild then proceeds
// through Replay, Admit and a fresh Dispatch with a new epoch.
void test_retry_releases_one_lease() {
  CHECK(edgellm::next_phase(Phase::InFlight, ActionKind::Retry) ==
        std::optional<Phase>{Phase::Preempted});
  CHECK(!edgellm::next_phase(Phase::Runnable, ActionKind::Retry).has_value());

  auto table = RequestTable::from(1);
  CHECK(table.has_value());
  if (!table)
    return;
  RequestTable t = std::move(table).value();
  RequestKey key = t.allocate(21).value();
  CHECK(t.apply(key, Action{ActionKind::Admit, 0}).has_value());
  const std::uint64_t epoch =
      t.apply(key, Action{ActionKind::Dispatch, 0}).value().epoch;
  CHECK(t.outstanding_leases() == 1);

  auto retried = t.apply(key, Action{ActionKind::Retry, epoch});
  CHECK(retried.has_value());
  if (retried)
    CHECK(retried.value().kind == edgellm::EffectKind::None);
  CHECK(t.phase_of(key).value() == Phase::Preempted);
  CHECK(t.outstanding_leases() == 0);
  CHECK(t.terminal_count(key).value() == 0);

  // Stale epoch: rejected before any mutation.
  auto stale = t.apply(key, Action{ActionKind::Retry, epoch - 1});
  CHECK(!stale.has_value());
  if (!stale)
    CHECK(stale.error().code() == StatusCode::invalid_argument);
  CHECK(t.phase_of(key).value() == Phase::Preempted);
  CHECK(t.outstanding_leases() == 0);

  // A repeated retry is outside the transition table.
  auto repeated = t.apply(key, Action{ActionKind::Retry, epoch});
  CHECK(!repeated.has_value());
  if (!repeated)
    CHECK(repeated.error().code() == StatusCode::internal_invariant);
  CHECK(t.phase_of(key).value() == Phase::Preempted);

  // Replay -> Admit -> Dispatch admits the rebuild with a new epoch.
  CHECK(t.apply(key, Action{ActionKind::Replay, 0}).has_value());
  CHECK(t.phase_of(key).value() == Phase::Queued);
  CHECK(t.apply(key, Action{ActionKind::Admit, 0}).has_value());
  CHECK(t.phase_of(key).value() == Phase::Runnable);
  auto dispatched = t.apply(key, Action{ActionKind::Dispatch, 0});
  CHECK(dispatched.has_value());
  if (dispatched)
    CHECK(dispatched.value().epoch == epoch + 1);
  CHECK(t.outstanding_leases() == 1);
}

// The owner's control decision is exactly one fenced transition:
// InFlight -> Cancelled, one PublishTerminal carrying the requested reason and
// one lease release. A repeated delivery is a terminal no-op and never a
// second terminal.
void test_control_commit_is_one_transition() {
  auto table = RequestTable::from(1);
  CHECK(table.has_value());
  if (!table)
    return;
  RequestTable t = std::move(table).value();
  RequestKey key = t.allocate(22).value();
  CHECK(t.apply(key, Action{ActionKind::Admit, 0}).has_value());
  const std::uint64_t epoch =
      t.apply(key, Action{ActionKind::Dispatch, 0}).value().epoch;
  CHECK(t.outstanding_leases() == 1);

  auto effects = t.apply(key, Action{ActionKind::ControlCommit, epoch,
                                     edgellm::EndReason::deadline});
  CHECK(effects.has_value());
  if (effects) {
    CHECK(effects.value().kind == edgellm::EffectKind::PublishTerminal);
    CHECK(effects.value().terminal_reason == edgellm::EndReason::deadline);
  }
  CHECK(t.phase_of(key).value() == Phase::Cancelled);
  CHECK(t.terminal_count(key).value() == 1);
  CHECK(t.outstanding_leases() == 0);

  // A stale epoch is rejected before any mutation.
  auto stale = t.apply(key, Action{ActionKind::ControlCommit, epoch - 1,
                                   edgellm::EndReason::deadline});
  CHECK(!stale.has_value());
  if (!stale)
    CHECK(stale.error().code() == StatusCode::invalid_argument);
  CHECK(t.terminal_count(key).value() == 1);

  // A repeated delivery is a harmless terminal no-op.
  CHECK(t.apply(key, Action{ActionKind::ControlCommit, epoch,
                            edgellm::EndReason::deadline})
            .has_value());
  CHECK(t.terminal_count(key).value() == 1);
}

void test_all_state_action_pairs() {
  constexpr Phase kPhases[] = {
      Phase::Queued,    Phase::Runnable, Phase::InFlight,  Phase::Draining,
      Phase::Preempted, Phase::Finished, Phase::Cancelled, Phase::Failed};
  constexpr ActionKind kActions[] = {
      ActionKind::Admit,   ActionKind::ZeroOutput, ActionKind::Dispatch,
      ActionKind::Preempt, ActionKind::Retry,      ActionKind::ControlCommit,
      ActionKind::Replay,  ActionKind::Progress,   ActionKind::LastStep,
      ActionKind::Error,   ActionKind::Overflow,   ActionKind::Fence,
      ActionKind::Cancel,  ActionKind::Detach,     ActionKind::Shutdown,
      ActionKind::Deadline};

  for (Phase phase : kPhases) {
    for (ActionKind action : kActions) {
      DrivenRequest driven = drive_to(phase);
      const std::uint64_t epoch = is_fenced_action(action) ? driven.epoch : 0;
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
  CHECK(
      table.value().apply(old_key, Action{ActionKind::Cancel, 0}).has_value());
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

RawLimits load_limits() {
  const std::string text =
      edgellm::test::read_file("configs/test_profiles/m2-01.json");
  const nlohmann::json json = nlohmann::json::parse(text);
  RawLimits raw;
  raw.slots = json.at("slots").get<std::uint32_t>();
  raw.ingress_count = json.at("ingress_count").get<std::uint32_t>();
  raw.ingress_bytes = json.at("ingress_bytes").get<std::uint64_t>();
  raw.mailbox_tokens = json.at("mailbox_tokens").get<std::uint32_t>();
  raw.max_prompt_tokens = json.at("max_prompt_tokens").get<std::uint32_t>();
  raw.max_prompt_bytes = json.at("max_prompt_bytes").get<std::uint64_t>();
  raw.max_new_tokens = json.at("max_new_tokens").get<std::uint32_t>();
  raw.context = json.at("context").get<std::uint32_t>();
  raw.vocab_size = json.at("vocab_size").get<std::uint32_t>();
  raw.seed = json.at("seed").get<std::uint64_t>();
  return raw;
}

Result<RequestSpec> make_spec(std::vector<TokenId> prompt,
                              std::uint32_t max_new = 1) {
  return RequestSpec::from(std::move(prompt), max_new,
                           SamplingOptions::greedy(), 0, Deadline::max());
}

void test_limits_validation() {
  const RawLimits base = load_limits();
  CHECK(edgellm::EngineLimits::from(base).has_value());

  RawLimits z = base;
  z.slots = 0;
  CHECK(!edgellm::EngineLimits::from(z).has_value());
  z = base;
  z.mailbox_tokens = 0;
  CHECK(!edgellm::EngineLimits::from(z).has_value());

  RawLimits small = base;
  small.max_prompt_bytes = 8; // below 5 tokens * 4 bytes
  CHECK(!edgellm::EngineLimits::from(small).has_value());

  RawLimits ctx = base;
  ctx.max_prompt_tokens = 9; // exceeds context 8
  CHECK(!edgellm::EngineLimits::from(ctx).has_value());
  ctx = base;
  ctx.max_new_tokens = 9; // exceeds context 8
  CHECK(!edgellm::EngineLimits::from(ctx).has_value());
}

void test_admission_is_all_or_nothing() {
  using edgellm::EngineLimits;
  using edgellm::Ingress;

  // Base fixture: two 2-ID prompts fill the 16-byte budget.
  {
    auto limits = EngineLimits::from(load_limits());
    CHECK(limits.has_value());
    if (!limits)
      return;
    auto ingress = Ingress::create(std::move(limits.value()));
    CHECK(ingress.has_value());
    if (!ingress)
      return;
    Ingress &in = *ingress.value();

    CHECK(in.accept(std::move(make_spec({1, 2}).value())).has_value());
    CHECK(in.accept(std::move(make_spec({3, 4}).value())).has_value());
    CHECK(in.queued_count() == 2);
    CHECK(in.queued_bytes() == 16);
    CHECK(in.cancel_cells() <= 3);
    CHECK(in.outstanding_handles() <= 3);

    const std::size_t count_before = in.queued_count();
    const std::uint64_t bytes_before = in.queued_bytes();
    auto third = in.accept(std::move(make_spec({5}).value()));
    CHECK(!third.has_value());
    if (!third)
      CHECK(third.error().code() == StatusCode::backpressure);
    CHECK(in.queued_count() == count_before);
    CHECK(in.queued_bytes() == bytes_before);

    auto taken = in.take();
    CHECK(taken.has_value());
    if (taken) {
      CHECK(taken->prompt.size() == 2);
      CHECK(in.queued_count() == 1);
      CHECK(in.queued_bytes() == 8);
    }
  }

  // Count cap raised to three: the third one-ID prompt still fails on bytes.
  {
    RawLimits raw = load_limits();
    raw.ingress_count = 3;
    auto limits = EngineLimits::from(raw);
    if (!limits)
      return;
    auto ingress = Ingress::create(std::move(limits.value()));
    if (!ingress)
      return;
    Ingress &in = *ingress.value();
    CHECK(in.accept(std::move(make_spec({1, 2}).value())).has_value());
    CHECK(in.accept(std::move(make_spec({3, 4}).value())).has_value());
    auto third = in.accept(std::move(make_spec({5}).value()));
    CHECK(!third.has_value());
    if (!third)
      CHECK(third.error().code() == StatusCode::backpressure);
  }

  // Byte cap raised to 32: the third prompt fails on count.
  {
    RawLimits raw = load_limits();
    raw.ingress_bytes = 32;
    auto limits = EngineLimits::from(raw);
    if (!limits)
      return;
    auto ingress = Ingress::create(std::move(limits.value()));
    if (!ingress)
      return;
    Ingress &in = *ingress.value();
    CHECK(in.accept(std::move(make_spec({1, 2}).value())).has_value());
    CHECK(in.accept(std::move(make_spec({3, 4}).value())).has_value());
    auto third = in.accept(std::move(make_spec({5}).value()));
    CHECK(!third.has_value());
    if (!third)
      CHECK(third.error().code() == StatusCode::backpressure);
  }

  // 12-byte cap: two IDs plus one ID fit exactly.
  {
    RawLimits raw = load_limits();
    raw.ingress_bytes = 12;
    auto limits = EngineLimits::from(raw);
    if (!limits)
      return;
    auto ingress = Ingress::create(std::move(limits.value()));
    if (!ingress)
      return;
    Ingress &in = *ingress.value();
    CHECK(in.accept(std::move(make_spec({1, 2}).value())).has_value());
    CHECK(in.accept(std::move(make_spec({3}).value())).has_value());
    CHECK(in.queued_bytes() == 12);
    CHECK(!in.accept(std::move(make_spec({4}).value())).has_value());
  }

  // Oversized caller capacity is normalized to retained storage.
  {
    auto limits = EngineLimits::from(load_limits());
    if (!limits)
      return;
    auto ingress = Ingress::create(std::move(limits.value()));
    if (!ingress)
      return;
    Ingress &in = *ingress.value();
    std::vector<TokenId> big;
    big.reserve(4096);
    big.push_back(1);
    big.push_back(2);
    auto spec = RequestSpec::from(std::move(big), 1, SamplingOptions::greedy(),
                                  0, Deadline::max());
    CHECK(spec.has_value());
    if (!spec)
      return;
    CHECK(in.accept(std::move(spec.value())).has_value());
    CHECK(in.queued_bytes() == 8);
  }

  // Injected storage failure rolls back with no state change.
  {
    auto limits = EngineLimits::from(load_limits());
    if (!limits)
      return;
    auto ingress = Ingress::create(std::move(limits.value()));
    if (!ingress)
      return;
    Ingress &in = *ingress.value();
    CHECK(in.accept(std::move(make_spec({1, 2}).value())).has_value());
    const std::size_t count_before = in.queued_count();
    const std::uint64_t bytes_before = in.queued_bytes();
    const std::size_t cells_before = in.cancel_cells();
    in.set_fail_storage_for_test(true);
    auto failed = in.accept(std::move(make_spec({3, 4}).value()));
    CHECK(!failed.has_value());
    if (!failed)
      CHECK(failed.error().code() == StatusCode::resource_exhausted);
    CHECK(in.queued_count() == count_before);
    CHECK(in.queued_bytes() == bytes_before);
    CHECK(in.cancel_cells() == cells_before);
    CHECK(in.accept(std::move(make_spec({3, 4}).value())).has_value());
  }
}

void test_id_source_exhaustion() {
  using edgellm::IdSource;
  auto counter = std::make_shared<std::atomic<std::uint64_t>>(
      std::numeric_limits<std::uint64_t>::max() - 1);
  IdSource ids(counter);
  auto last = ids.next();
  CHECK(last.has_value());
  if (last)
    CHECK(last.value() == std::numeric_limits<std::uint64_t>::max() - 1);
  auto exhausted = ids.next();
  CHECK(!exhausted.has_value());
  if (!exhausted)
    CHECK(exhausted.error().code() == StatusCode::resource_exhausted);
}

void test_id_source_no_alias() {
  using edgellm::IdSource;
  auto counter = std::make_shared<std::atomic<std::uint64_t>>(1);
  IdSource first(counter);
  IdSource second(counter);
  auto id1 = first.next();
  auto id2 = second.next();
  CHECK(id1.has_value() && id2.has_value());
  if (id1 && id2)
    CHECK(id1.value() != id2.value());
}

} // namespace

int main() {
  test_full_ring_keeps_first_terminal();
  test_ring_wrap_and_independent_terminal_capacity();
  test_live_empty_mailbox_reports_timeout();
  test_zero_capacity_rejected();
  test_request_spec_rejects_malformed_input();
  test_retry_releases_one_lease();
  test_control_commit_is_one_transition();
  test_all_state_action_pairs();
  test_stale_keys_rejected_before_indexing();
  test_reuse_requires_both_releases();
  test_generation_wrap_and_epoch_exhaustion();
  test_limits_validation();
  test_admission_is_all_or_nothing();
  test_id_source_exhaustion();
  test_id_source_no_alias();

  if (edgellm::test::failures == 0) {
    std::printf("request_lifecycle: pass\n");
    return 0;
  }
  std::fprintf(stderr, "request_lifecycle: %d failures\n",
               edgellm::test::failures);
  return 1;
}
