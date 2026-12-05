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

// T-M0-06.mock_events: the mock event script reports pending first, then
// exactly one terminal success or error, and repeats the terminal state.

#include <cstdio>
#include <span>

#include <edgellm/backend/mock_events.hpp>

namespace {

int failures = 0;

void check(bool condition, const char *expression, int line) {
  if (!condition) {
    std::fprintf(stderr, "FAIL line %d: %s\n", line, expression);
    ++failures;
  }
}

#define CHECK(expression) check((expression), #expression, __LINE__)

void test_pending_then_ok() {
  const edgellm::MockEventStep steps[] = {
      {edgellm::CompletionState::pending, edgellm::StatusCode::ok, 5},
      {edgellm::CompletionState::ok, edgellm::StatusCode::ok, 0},
  };
  edgellm::MockEventStream stream(steps);

  auto first = stream.poll();
  CHECK(first.state == edgellm::CompletionState::pending);
  CHECK(first.operation_status == edgellm::StatusCode::ok);
  CHECK(first.delay_ns == 5);
  CHECK(!stream.exhausted());

  auto second = stream.poll();
  CHECK(second.state == edgellm::CompletionState::ok);
  CHECK(second.delay_ns == 0);
  CHECK(stream.exhausted());

  auto repeated = stream.poll();
  CHECK(repeated.state == edgellm::CompletionState::ok);
}

void test_pending_then_error() {
  const edgellm::MockEventStep steps[] = {
      {edgellm::CompletionState::pending, edgellm::StatusCode::ok, 1},
      {edgellm::CompletionState::error, edgellm::StatusCode::device_lost, 0},
  };
  edgellm::MockEventStream stream(steps);

  CHECK(stream.poll().state == edgellm::CompletionState::pending);
  auto terminal = stream.poll();
  CHECK(terminal.state == edgellm::CompletionState::error);
  CHECK(terminal.operation_status == edgellm::StatusCode::device_lost);
  CHECK(stream.poll().state == edgellm::CompletionState::error);
}

void test_pending_only_script_fails_closed() {
  const edgellm::MockEventStep steps[] = {
      {edgellm::CompletionState::pending, edgellm::StatusCode::ok, 3},
  };
  edgellm::MockEventStream stream(steps);

  CHECK(stream.poll().state == edgellm::CompletionState::pending);

  auto failed = stream.poll();
  CHECK(failed.state == edgellm::CompletionState::error);
  CHECK(failed.operation_status == edgellm::StatusCode::internal_invariant);
  CHECK(stream.exhausted());

  auto repeated = stream.poll();
  CHECK(repeated.state == edgellm::CompletionState::error);
  CHECK(repeated.operation_status == edgellm::StatusCode::internal_invariant);
}

void test_reset_and_empty_script() {
  const edgellm::MockEventStep steps[] = {
      {edgellm::CompletionState::pending, edgellm::StatusCode::ok, 2},
      {edgellm::CompletionState::ok, edgellm::StatusCode::ok, 0},
  };
  edgellm::MockEventStream stream(steps);
  CHECK(stream.poll().state == edgellm::CompletionState::pending);
  stream.reset();
  CHECK(!stream.exhausted());
  CHECK(stream.poll().state == edgellm::CompletionState::pending);

  edgellm::MockEventStream empty(
      std::span<const edgellm::MockEventStep>{});
  auto poll = empty.poll();
  CHECK(poll.state == edgellm::CompletionState::error);
  CHECK(poll.operation_status == edgellm::StatusCode::internal_invariant);
}

} // namespace

int main() {
  test_pending_then_ok();
  test_pending_then_error();
  test_pending_only_script_fails_closed();
  test_reset_and_empty_script();
  if (failures != 0) {
    std::fprintf(stderr, "%d failure(s)\n", failures);
    return 1;
  }
  return 0;
}
