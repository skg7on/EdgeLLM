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
#include "test_support.hpp"

namespace {

using edgellm::Deadline;
using edgellm::Event;
using edgellm::Mailbox;
using edgellm::RequestHandle;
using edgellm::RequestSpec;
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

} // namespace

int main() {
  test_full_ring_keeps_first_terminal();
  test_ring_wrap_and_independent_terminal_capacity();
  test_live_empty_mailbox_reports_timeout();
  test_zero_capacity_rejected();
  test_request_spec_rejects_malformed_input();

  if (edgellm::test::failures == 0) {
    std::printf("request_lifecycle: pass\n");
    return 0;
  }
  std::fprintf(stderr, "request_lifecycle: %d failures\n",
               edgellm::test::failures);
  return 1;
}
